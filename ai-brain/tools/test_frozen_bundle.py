#!/usr/bin/env python3
"""Exercise a frozen AI Brain app with host Python and temp paths unavailable.

This same-OS smoke launches the frozen executable directly with an empty PATH,
checks the local UI/status endpoint, and verifies all state/temp paths stay on
the package volume. With ``--model-inference``, it additionally sends one real
chat request through the in-process Transformers runtime; no model server is
started. A nonempty response proves execution, not semantic correctness.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.build_frozen_app import _model_package_summary  # noqa: E402


class SmokeTestError(RuntimeError):
    """The frozen bundle did not demonstrate portable UI startup."""


def _validate_bundle_tree(bundle: Path) -> None:
    for path in bundle.rglob("*"):
        if not path.is_symlink():
            continue
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(bundle.resolve())
        except (OSError, ValueError) as exc:
            raise SmokeTestError(f"bundle contains a broken or escaping symlink: {path}") from exc


def _select_executable(bundle: Path) -> Path:
    name = "AI_Brain.exe" if os.name == "nt" else "AI_Brain"
    executable = bundle / name
    if not executable.is_file():
        raise SmokeTestError(f"frozen executable is missing: {executable}")
    if os.name != "nt" and not os.access(executable, os.X_OK):
        raise SmokeTestError(f"frozen executable is not executable: {executable}")
    return executable


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _get(url: str, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"Connection": "close"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read(4 * 1024 * 1024 + 1)


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connection": "close",
            "Origin": url.rsplit("/", 1)[0],
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise SmokeTestError("chat response exceeded the smoke-test size limit")
    result = json.loads(raw.decode("utf-8"))
    if not isinstance(result, dict):
        raise SmokeTestError("chat response is not a JSON object")
    return result


def _probe_windows_batch_launcher(app_root: Path, env: dict[str, str], timeout: float) -> None:
    """Exercise the generated Windows launcher before starting the UI directly."""
    runtime_temp = app_root / "runtime" / "tmp"
    if runtime_temp.is_symlink():
        raise SmokeTestError("package runtime temp path is a symlink")
    if runtime_temp.is_dir():
        runtime_temp.rmdir()
    elif runtime_temp.exists():
        raise SmokeTestError("package runtime temp path is not a directory")

    system_root = env.get("SystemRoot") or env.get("WINDIR")
    if not system_root:
        raise SmokeTestError("Windows SystemRoot is unavailable for the batch launcher probe")
    command_processor = Path(system_root) / "System32" / "cmd.exe"
    if not command_processor.is_file():
        raise SmokeTestError(f"Windows command processor is missing: {command_processor}")

    result = subprocess.run(
        [str(command_processor), "/d", "/c", "start_brain.bat", "--check-runtime"],
        cwd=app_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=min(timeout, 30.0),
        check=False,
    )
    if result.returncode not in {0, 2}:
        raise SmokeTestError(
            "Windows launcher runtime probe failed "
            f"(exit {result.returncode}):\\n{(result.stdout + result.stderr)[-4000:]}"
        )
    if not runtime_temp.is_dir() or runtime_temp.is_symlink():
        raise SmokeTestError("Windows launcher did not create a drive-local runtime/tmp directory")
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise SmokeTestError(f"Windows launcher did not return a runtime report: {result.stdout[-2000:]}") from exc
    if not isinstance(report, dict) or report.get("native_engine_started") is not False:
        raise SmokeTestError("Windows launcher runtime probe unexpectedly started a model engine")
    if report.get("model_request_sent") is not False or report.get("inference_verified") is not False:
        raise SmokeTestError("Windows launcher runtime probe must remain discovery-only")


def _run(
    bundle_source: Path,
    timeout_seconds: float,
    *,
    model_inference: bool = False,
    model_source: Path | None = None,
) -> dict:
    _validate_bundle_tree(bundle_source)
    _select_executable(bundle_source)
    model_summary = _model_package_summary(model_source, verify_hashes=True)
    if model_source is not None and not model_summary["assets_complete"]:
        raise SmokeTestError(
            "model source does not satisfy the pinned contract: "
            + str(model_summary.get("reason"))
        )
    if model_inference and not model_summary["assets_complete"]:
        raise SmokeTestError("--model-inference requires a pinned model source")

    with tempfile.TemporaryDirectory(prefix="ai-brain-frozen-smoke-") as temp_name:
        sandbox = Path(temp_name)
        app_root = sandbox / "app"
        shared_root = sandbox / "shared-data"
        shutil.copytree(bundle_source, app_root, symlinks=True)
        shared_root.mkdir()
        if model_summary["assets_complete"] and model_source is not None:
            (shared_root / "models").mkdir()
            shutil.copytree(model_source, shared_root / "models" / "brain_model", symlinks=True)
        executable = _select_executable(app_root)

        # These directories represent the host profile and host temp location.
        host_home = sandbox / "host-home"
        host_temp = sandbox / "host-temp"
        host_home.mkdir()
        host_temp.mkdir()
        env = os.environ.copy()
        for key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONEXECUTABLE",
            "PYTHONUSERBASE",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
        ):
            env.pop(key, None)
        env["PATH"] = ""
        env["TMPDIR"] = str(host_temp)
        env["TEMP"] = str(host_temp)
        env["TMP"] = str(host_temp)
        env["AI_BRAIN_DATA_ROOT"] = str(shared_root)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        if os.name == "nt":
            env["USERPROFILE"] = str(host_home)
            env["APPDATA"] = str(host_home / "AppData" / "Roaming")
            env["LOCALAPPDATA"] = str(host_home / "AppData" / "Local")
        else:
            env["HOME"] = str(host_home)
            env["XDG_CACHE_HOME"] = str(host_home / ".cache")
            env["XDG_CONFIG_HOME"] = str(host_home / ".config")

        if os.name == "nt":
            _probe_windows_batch_launcher(app_root, env, timeout_seconds)

        port = _free_port()
        launch_target = (
            app_root / "start_brain.sh" if os.name != "nt" else executable
        )
        command = [str(launch_target), "--host", "127.0.0.1", "--port", str(port)]
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen(
            command,
            cwd=app_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            creationflags=creationflags,
        )
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + timeout_seconds
        status_payload = None
        html_payload = None
        model_inference_verified = False
        model_request_sent = False
        try:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    output = process.communicate(timeout=5)[0]
                    raise SmokeTestError(
                        f"frozen app exited with status {process.returncode}:\n{output[-8000:]}"
                    )
                try:
                    status_code, raw_status = _get(base_url + "/api/status", timeout=2)
                    if status_code == 200 and len(raw_status) <= 4 * 1024 * 1024:
                        status_payload = json.loads(raw_status.decode("utf-8"))
                        html_code, html_payload = _get(base_url + "/", timeout=5)
                        if html_code == 200:
                            break
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
                    time.sleep(0.25)
            if status_payload is None or html_payload is None:
                raise SmokeTestError(
                    f"frozen app did not serve UI/status within {timeout_seconds:g} seconds"
                )
            if b"<html" not in html_payload.lower():
                raise SmokeTestError("root route did not return the packaged web UI")
            if not isinstance(status_payload, dict) or "cpu_runtime" not in status_payload:
                raise SmokeTestError("status endpoint omitted the in-process model runtime report")
            cpu_status = status_payload["cpu_runtime"]
            if cpu_status.get("execution_mode") != "in_process":
                raise SmokeTestError("portable runtime did not report in-process execution")
            if cpu_status.get("separate_model_server_required") is not False:
                raise SmokeTestError("portable inference must not require a separate model server")
            if cpu_status.get("separate_process_started") is not False:
                raise SmokeTestError("portable inference unexpectedly started a separate process")
            if model_inference:
                response = _post_json(
                    base_url + "/api/chat",
                    {"question": "2 + 2 = ? 답만 간단히 말해 주세요."},
                    timeout=max(timeout_seconds, 900.0),
                )
                engine = response.get("engine")
                answer = response.get("answer")
                if not isinstance(engine, dict) or not str(answer or "").strip():
                    raise SmokeTestError("local model did not return a nonempty chat response")
                if engine.get("execution_mode") != "in_process":
                    runtime = engine.get("local_model_runtime")
                    runtime = runtime if isinstance(runtime, dict) else {}
                    diagnostic = {
                        "execution_mode": engine.get("execution_mode"),
                        "selection": engine.get("selection"),
                        "runtime_status": runtime.get("status"),
                        "runtime_reason": runtime.get("reason"),
                        "available_gib": runtime.get("available_gib"),
                        "required_available_gib": runtime.get("required_available_gib"),
                        "memory_observation": runtime.get("memory_observation"),
                        "missing_dependencies": runtime.get("missing_dependencies"),
                    }
                    raise SmokeTestError(
                        "chat response did not use the in-process model: "
                        + json.dumps(diagnostic, ensure_ascii=True, sort_keys=True)
                    )
                if engine.get("inference_verified") is not True:
                    raise SmokeTestError("chat response did not record inference execution")
                observation = engine.get("request_observation")
                if not isinstance(observation, dict) or observation.get("separate_model_server_required") is not False:
                    raise SmokeTestError("chat response claimed a separate model server requirement")
                model_inference_verified = True
                model_request_sent = True
                response_status = response.get("status")
                if isinstance(response_status, dict):
                    cpu_status = response_status.get("cpu_runtime", cpu_status)
            elif cpu_status.get("native_engine_started") is not False:
                raise SmokeTestError("status inspection unexpectedly loaded the local model")
            if not model_inference and cpu_status.get("model_request_sent") is not False:
                raise SmokeTestError("status-only smoke test unexpectedly sent a model request")
            if not model_inference and cpu_status.get("inference_verified") is not False:
                raise SmokeTestError("status-only smoke test must not claim model inference")
            expected_temp = (shared_root / "runtime" / "tmp").resolve()
            if not expected_temp.is_dir():
                raise SmokeTestError("portable runtime temp directory was not created on the shared drive root")
        finally:
            if process.poll() is None:
                try:
                    if os.name == "nt":
                        process.terminate()
                    else:
                        process.send_signal(signal.SIGINT)
                    process.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=10)
            output = process.communicate(timeout=5)[0] if process.stdout else ""

        if any(host_temp.iterdir()):
            raise SmokeTestError("frozen app wrote temporary data outside the package drive")
        if any(host_home.iterdir()):
            raise SmokeTestError("frozen app wrote profile data outside the package drive")

        return {
            "ok": True,
            "target_os": sys.platform,
            "executable": executable.name,
            "host_python_path_disabled": True,
            "host_temp_write_count": 0,
            "host_profile_write_count": 0,
            "ui_http_status": 200,
            "status_http_status": 200,
            "execution_mode": cpu_status["execution_mode"],
            "separate_model_server_required": cpu_status["separate_model_server_required"],
            "separate_process_started": cpu_status["separate_process_started"],
            "native_engine_started": cpu_status["native_engine_started"],
            "model_request_sent": model_request_sent,
            "inference_verified": model_inference_verified,
            "model_inference_verified": model_inference_verified,
            "semantic_correctness_verified": False,
            "app_logs_tail": output.splitlines()[-12:],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument(
        "--model-inference",
        action="store_true",
        help="send one real chat request through the bundled in-process model",
    )
    parser.add_argument(
        "--model-source",
        type=Path,
        help="verified shared models/brain_model directory used for the inference smoke",
    )
    args = parser.parse_args(argv)
    try:
        bundle = args.bundle.expanduser().resolve(strict=True)
        if not bundle.is_dir():
            raise SmokeTestError(f"bundle is not a directory: {bundle}")
        result = _run(
            bundle,
            args.timeout_seconds,
            model_inference=args.model_inference,
            model_source=args.model_source,
        )
    except (OSError, SmokeTestError, subprocess.TimeoutExpired) as exc:
        print(f"[AI Brain] Frozen bundle smoke test failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
