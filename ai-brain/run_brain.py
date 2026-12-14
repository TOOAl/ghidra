#!/usr/bin/env python3
"""Shared OS entry point for the portable brain.

The default inference path loads a local, manifest-checked Transformers model
inside the AI Brain process. No inference server, model subprocess, download, or
host Python installation is required by the portable app. ``--check-runtime``
only inspects local files/RAM; legacy external endpoints remain opt-in through an
explicit runtime profile. Missing or uncertain inputs retain memory mode.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 10):  # noqa: UP036 - provide a clear direct-launch error
    raise SystemExit("Python 3.10 or newer is required")

from brain_engine.portable_paths import (  # noqa: E402 - version guard above
    PortablePathError,
    application_root,
    configure_portable_temp,
)

ROOT = application_root(__file__)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    configure_portable_temp(ROOT)
except PortablePathError as exc:
    raise SystemExit(f"[AI Brain] Portable drive is not writable: {exc}") from exc

from brain_engine.local_inference import LocalTransformersRuntime  # noqa: E402 - configure paths first
from brain_engine.slm_bridge import PortableSLMBridge  # noqa: E402 - configure paths first


def _configure_console_output() -> None:
    """Keep non-ASCII diagnostics from crashing legacy Windows consoles.

    Preserve the host's current encoding where possible, but escape characters
    it cannot represent. In particular, the frozen UI prints Unicode status
    icons after this entry point hands control to ``launch_brain``.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            # GUI/embedded streams may not support changing their error policy.
            pass


def runtime_report(root: Path) -> dict:
    engine = PortableSLMBridge(root / "models").detect_active_engine()
    local_plan = LocalTransformersRuntime(root / "models").status()
    local_candidate = local_plan.get("status") in {
        "model_candidate_ready",
        "model_loaded",
        "inference_response_observed",
    }
    return {
        "schema": 2,
        "root": str(root.resolve()),
        "profile_path": str(root / "state" / "runtime_profile.json"),
        "engine_start_policy": "direct_in_process_local_model_on_demand_else_memory",
        "execution_mode": "in_process",
        "separate_model_server_required": False,
        "network_required": False,
        "native_engine_started": False,
        "model_request_sent": False,
        "request_candidate": bool(engine.get("online")),
        "cpu_start_candidate": local_candidate,
        "selection": engine.get("selection"),
        "automatic_plan": engine.get("automatic_plan"),
        "cpu_runtime_plan": local_plan,
        "probes": engine.get("probes", []),
        "inference_verified": bool(local_plan.get("inference_verified")),
        "note": (
            "Inspection only. The local Transformers/PyTorch model loads and generates "
            "inside the AI Brain process on demand; no separate inference "
            "server is started. A missing model or failed RAM preflight leaves "
            "grounded memory mode available."
        ),
    }


def main(argv=None) -> int:
    _configure_console_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-runtime", action="store_true")
    mode.add_argument(
        "--probe-runtime",
        action="store_true",
        help="Legacy opt-in external Ollama probe; requires a user policy file",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    # In-process inference reads only the manifest-verified model beside this app.
    # Do not set model-server environment variables during normal startup.
    report = runtime_report(ROOT)
    if args.probe_runtime:
        from brain_engine.runtime_validation import validate_loaded_candidate

        try:
            policy = json.loads(
                (ROOT / "state" / "runtime_probe_policy.json").read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            policy = None
        validation = validate_loaded_candidate(
            report.get("automatic_plan") or {}, policy
        )
        report["validation"] = validation
        report["model_request_sent"] = validation["model_request_sent"]
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0 if validation["status"] == "response_observed" else 2
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.check_runtime:
        return (
            0 if (report["request_candidate"] or report["cpu_start_candidate"]) else 2
        )
    # PyInstaller's executable is not a general-purpose Python interpreter, so
    # a frozen build must enter the UI in-process instead of executing a .py file
    # through sys.executable. Source runs keep the existing child-process model.
    ui_args = ["--host", args.host, "--port", str(args.port)]
    if getattr(sys, "frozen", False):
        from launch_brain import main as launch_ui

        launch_ui(ui_args)
        return 0

    # No shell command construction. The UI owns any eligible bundled CPU server
    # and falls back to memory mode if startup or resource checks do not pass.
    return subprocess.call(
        [sys.executable, str(ROOT / "launch_brain.py"), *ui_args],
        cwd=ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())
