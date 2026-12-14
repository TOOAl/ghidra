"""CPU-only local GGUF planning and supervised runtime startup.

This module never downloads a model or binary. It considers only a bundled
``runtime/llama-server[.exe]`` beside the source root or frozen app executable,
and regular ``models/*.gguf`` files under the shared data root. RAM selection
uses a conservative preflight heuristic, not proof of fit. Missing or uncertain
inputs, startup failures, and unexpected endpoints leave the brain in memory
mode. The managed server is always launched with zero GPU layers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

GIB = 1024**3
DEFAULT_CONTEXT_TOKENS = 2048
RAM_WEIGHT_MULTIPLIER = 1.5
RAM_FIXED_HEADROOM_GIB = 1.5
CPU_SERVER_HOST = "127.0.0.1"
CPU_SERVER_PORT = 8080
CPU_SERVER_START_TIMEOUT_SECONDS = 90.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirect_refused")


def cpu_model_alias(filename: str) -> str:
    """Return a stable, non-user-controlled OpenAI API alias for a GGUF file."""
    digest = hashlib.sha256(os.fsencode(filename)).hexdigest()[:16]
    return f"ai-brain-{digest}"


def _loopback_model_ids(timeout: float = 1.0) -> list[str]:
    """Read only the fixed local llama.cpp model-list endpoint."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(
        f"http://{CPU_SERVER_HOST}:{CPU_SERVER_PORT}/v1/models",
        headers={"Accept": "application/json"},
    )
    with opener.open(request, timeout=timeout) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise ValueError("model_list_response_too_large")
    payload = json.loads(raw.decode("utf-8"))
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("invalid_model_list_schema")
    model_ids = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid_model_list_entry")
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 128:
            raise ValueError("invalid_model_id")
        model_ids.append(model_id)
    return sorted(set(model_ids))


def estimate_required_available_gib(
    model_bytes: int,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float | None:
    """Return a conservative RAM floor estimate for a local GGUF file.

    Formula: 1.5x file size + 1.5 GiB fixed headroom, plus a small context
    allowance above 2,048 tokens. Architecture, mmap behavior, KV-cache type,
    and other resident processes vary, so this estimate is explicitly not a fit
    guarantee. The server is started only if the observed available RAM clears
    the estimate; later failures still fall back to memory mode.
    """
    if type(model_bytes) is not int or model_bytes <= 0:
        return None
    if type(context_tokens) is not int or context_tokens < 512 or context_tokens > 8192:
        return None
    model_gib = model_bytes / GIB
    context_headroom = max(0, context_tokens - DEFAULT_CONTEXT_TOKENS) / 8192
    estimate = model_gib * RAM_WEIGHT_MULTIPLIER + RAM_FIXED_HEADROOM_GIB + context_headroom
    # Round upward to a quarter GiB; never round a resource floor down.
    return math.ceil(estimate * 4) / 4


def choose_cpu_model(
    model_paths: Iterable[Path],
    memory: dict[str, Any],
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> dict[str, Any]:
    """Choose the largest local GGUF whose conservative RAM floor fits.

    Unknown RAM, symlinks, malformed files, and no-fit cases fail closed. The
    result contains paths relative to the brain root and is safe to serialize.
    """
    if not isinstance(memory, dict) or memory.get("status") != "measured":
        return {
            "status": "memory_fallback",
            "reason": "memory_unknown",
            "selected_model": None,
            "runtime_verified": False,
        }
    available = memory.get("available_gb")
    if (
        type(available) not in (int, float)
        or not math.isfinite(available)
        or available < 0
    ):
        return {
            "status": "memory_fallback",
            "reason": "memory_unknown",
            "selected_model": None,
            "runtime_verified": False,
        }

    candidates = []
    for path in model_paths:
        try:
            if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".gguf":
                continue
            size_bytes = path.stat().st_size
        except OSError:
            continue
        required = estimate_required_available_gib(size_bytes, context_tokens)
        if required is None:
            continue
        candidates.append(
            {
                "model": path.stem,
                "file": path.name,
                "size_bytes": size_bytes,
                "required_available_gib": required,
                "fit_basis": "1.5x_gguf_size_plus_headroom_estimate",
            }
        )

    if not candidates:
        return {
            "status": "memory_fallback",
            "reason": "no_local_gguf_model",
            "selected_model": None,
            "runtime_verified": False,
        }
    fitting = [item for item in candidates if item["required_available_gib"] <= available]
    if not fitting:
        return {
            "status": "memory_fallback",
            "reason": "memory_below_model_floor",
            "selected_model": None,
            "available_gib": available,
            "smallest_required_gib": min(
                item["required_available_gib"] for item in candidates
            ),
            "candidate_count": len(candidates),
            "runtime_verified": False,
        }

    # Prefer the largest model that fits; the filename tie-break is stable.
    chosen = max(fitting, key=lambda item: (item["size_bytes"], item["file"]))
    return {
        "status": "candidate_selected",
        "reason": None,
        "selected_model": chosen,
        "available_gib": available,
        "candidate_count": len(candidates),
        "fitting_count": len(fitting),
        "context_tokens": context_tokens,
        "runtime_verified": False,
        "cpu_only_enforced_by": "llama-server --n-gpu-layers 0",
        "fit_limitation": "OS/cgroup observation and size heuristic; not a model-fit guarantee",
    }


def _resolve_runtime_root(
    data_root: Path, configured_root: Path | str | None = None
) -> tuple[Path | None, str | None]:
    """Resolve the native app bundle separately from the shared writable data root.

    Multi-platform external drives keep models/state at the drive root but place
    each frozen executable and its native ``runtime/`` beside that executable.
    Source runs continue to use the AI Brain directory for both roots.
    """
    configured = configured_root
    if configured is None:
        configured = os.environ.get("AI_BRAIN_RUNTIME_ROOT", "").strip() or None
    if configured is not None:
        candidate = Path(os.path.expandvars(str(configured))).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            return None, f"cpu_runtime_root_unavailable:{type(exc).__name__}"
        if not resolved.is_dir():
            return None, "cpu_runtime_root_unavailable:not_a_directory"
        return resolved, None

    if getattr(sys, "frozen", False):
        try:
            executable_dir = Path(sys.executable).resolve(strict=True).parent
        except (OSError, RuntimeError) as exc:
            return None, f"cpu_runtime_root_unavailable:{type(exc).__name__}"
        if not executable_dir.is_dir():
            return None, "cpu_runtime_root_unavailable:not_a_directory"
        return executable_dir, None

    return Path(data_root).resolve(), None


def _server_binary(
    root: Path, runtime_root: Path | str | None = None
) -> Path | None:
    resolved_root, error = _resolve_runtime_root(Path(root), runtime_root)
    if error or resolved_root is None:
        return None
    runtime = resolved_root / "runtime"
    try:
        if runtime.is_symlink() or not runtime.is_dir():
            return None
        resolved_runtime = runtime.resolve(strict=True)
        resolved_runtime.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError):
        return None

    names = ("llama-server.exe",) if os.name == "nt" else ("llama-server",)
    for name in names:
        path = runtime / name
        if path.is_file() and not path.is_symlink():
            if os.name == "nt" or os.access(path, os.X_OK):
                try:
                    resolved_path = path.resolve(strict=True)
                    resolved_path.relative_to(resolved_runtime)
                except (OSError, RuntimeError, ValueError):
                    continue
                return resolved_path
    return None


def _cpu_thread_count() -> int:
    """Respect CPU affinity where exposed, with a conservative upper bound."""
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, min(count, 8))


def has_explicit_runtime_profile(root: Path) -> bool:
    """Treat any profile path entry, including a broken symlink, as user policy."""
    path = Path(root) / "state" / "runtime_profile.json"
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        # If profile ownership cannot be inspected, do not start managed runtime.
        return True
    return True


def _unknown_memory(reason: str = "memory_observation_failed") -> dict[str, Any]:
    return {"status": "error", "reason": reason, "available_gb": None}


def plan_cpu_runtime(
    root: Path,
    memory: dict[str, Any] | None = None,
    *,
    runtime_root: Path | str | None = None,
) -> dict[str, Any]:
    """Side-effect-free CPU runtime plan for status/check commands."""
    root = Path(root)
    if has_explicit_runtime_profile(root):
        return {
            "status": "explicit_profile_preserved",
            "reason": None,
            "selected_model": None,
            "native_engine_started": False,
            "model_request_sent": False,
            "inference_verified": False,
        }

    resolved_runtime_root, runtime_error = _resolve_runtime_root(root, runtime_root)
    if runtime_error or resolved_runtime_root is None:
        return {
            "status": "memory_fallback",
            "reason": runtime_error or "cpu_runtime_root_unavailable",
            "selected_model": None,
            "binary": None,
            "native_engine_started": False,
            "model_request_sent": False,
            "inference_verified": False,
        }
    binary = _server_binary(root, resolved_runtime_root)
    if binary is None:
        return {
            "status": "memory_fallback",
            "reason": "cpu_llama_server_missing",
            "selected_model": None,
            "binary": None,
            "native_engine_started": False,
            "model_request_sent": False,
            "inference_verified": False,
        }
    if memory is None:
        try:
            from .host_probe import _detect_memory_gb

            memory = _detect_memory_gb()
        except Exception as exc:
            memory = _unknown_memory(type(exc).__name__)
    plan = choose_cpu_model((root / "models").glob("*.gguf"), memory)
    return {
        **plan,
        "binary": binary.relative_to(resolved_runtime_root).as_posix(),
        "native_engine_started": False,
        "model_request_sent": False,
        "inference_verified": False,
    }


def _runtime_child_environment(runtime_root: Path) -> dict[str, str]:
    """Make adjacent native dependencies discoverable to the managed server."""
    env = os.environ.copy()
    runtime = runtime_root / "runtime"
    directories = [
        runtime,
        runtime / "lib",
        runtime / "bin",
        runtime_root / "_internal",
    ]
    prefixes = [str(path) for path in directories if path.is_dir()]
    if not prefixes:
        return env

    if os.name == "nt":
        variable = "PATH"
    elif sys.platform == "darwin":
        variable = "DYLD_LIBRARY_PATH"
    else:
        variable = "LD_LIBRARY_PATH"
    inherited = env.get(variable, "")
    env[variable] = os.pathsep.join(prefixes + ([inherited] if inherited else []))

    # The child may launch companion tools by name; keep the matching app's
    # native directories ahead of unrelated host installations on every OS.
    inherited_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(
        prefixes + ([inherited_path] if inherited_path else [])
    )
    return env


class CpuModelRuntime:
    """Own a bundled CPU llama-server for the lifetime of the brain UI."""

    def __init__(
        self,
        root: Path,
        memory_reader: Callable[[], dict[str, Any]] | None = None,
        popen: Callable[..., subprocess.Popen] | None = None,
        model_list_reader: Callable[[], list[str]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        startup_timeout: float = CPU_SERVER_START_TIMEOUT_SECONDS,
        runtime_root: Path | str | None = None,
    ) -> None:
        self.root = Path(root)
        self.runtime_root = runtime_root
        if memory_reader is None:
            from .host_probe import _detect_memory_gb

            memory_reader = _detect_memory_gb
        self._memory_reader = memory_reader
        self._popen = subprocess.Popen if popen is None else popen
        self._model_list_reader = (
            _loopback_model_ids if model_list_reader is None else model_list_reader
        )
        self._sleep = sleep
        self._clock = clock
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen | None = None
        self._profile_dir: tempfile.TemporaryDirectory | None = None
        self.profile_path: Path | None = None
        self.status = plan_cpu_runtime(self.root, runtime_root=self.runtime_root)

    def _read_memory(self) -> dict[str, Any]:
        try:
            result = self._memory_reader()
        except Exception as exc:
            return _unknown_memory(type(exc).__name__)
        return result if isinstance(result, dict) else _unknown_memory("invalid_memory_result")

    def start_if_available(self) -> Path | None:
        """Start only a bundled CPU binary/model pair; otherwise leave memory mode."""
        if has_explicit_runtime_profile(self.root):
            self.status = plan_cpu_runtime(
                self.root, runtime_root=self.runtime_root
            )
            return None
        if self.process is not None and self.process.poll() is None:
            return self.profile_path

        resolved_runtime_root, runtime_error = _resolve_runtime_root(
            self.root, self.runtime_root
        )
        if runtime_error or resolved_runtime_root is None:
            self.status = plan_cpu_runtime(
                self.root, runtime_root=self.runtime_root
            )
            return None
        binary = _server_binary(self.root, resolved_runtime_root)
        if binary is None:
            self.status = plan_cpu_runtime(
                self.root, runtime_root=resolved_runtime_root
            )
            return None
        binary_relative = binary.relative_to(resolved_runtime_root).as_posix()
        selection = choose_cpu_model(
            (self.root / "models").glob("*.gguf"), self._read_memory()
        )
        if selection["status"] != "candidate_selected":
            self.status = {
                **selection,
                "binary": binary_relative,
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            return None

        try:
            with socket.create_connection((CPU_SERVER_HOST, CPU_SERVER_PORT), timeout=0.2):
                self.status = {
                    **selection,
                    "status": "memory_fallback",
                    "reason": "cpu_server_port_in_use",
                    "native_engine_started": False,
                    "model_request_sent": False,
                    "inference_verified": False,
                }
                return None
        except OSError:
            pass

        model = self.root / "models" / selection["selected_model"]["file"]
        alias = cpu_model_alias(model.name)
        threads = _cpu_thread_count()
        command = [
            str(binary),
            "--model",
            str(model),
            "--alias",
            alias,
            "--host",
            CPU_SERVER_HOST,
            "--port",
            str(CPU_SERVER_PORT),
            "--n-gpu-layers",
            "0",
            "--ctx-size",
            str(DEFAULT_CONTEXT_TOKENS),
            "--threads",
            str(threads),
        ]
        try:
            self.process = self._popen(
                command,
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=(os.name != "nt"),
                env=_runtime_child_environment(resolved_runtime_root),
            )
        except (OSError, ValueError) as exc:
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": f"cpu_server_start_failed:{type(exc).__name__}",
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            return None

        deadline = self._clock() + self.startup_timeout
        while self._clock() < deadline:
            if self.process.poll() is not None:
                self.status = {
                    **selection,
                    "status": "memory_fallback",
                    "reason": "cpu_server_exited_before_ready",
                    "native_engine_started": False,
                    "model_request_sent": False,
                    "inference_verified": False,
                }
                self.stop()
                return None
            try:
                ids = self._model_list_reader()
                if not isinstance(ids, list):
                    self.status = {
                        **selection,
                        "status": "memory_fallback",
                        "reason": "unexpected_cpu_server_model_list",
                        "native_engine_started": False,
                        "model_request_sent": False,
                        "inference_verified": False,
                    }
                    self.stop()
                    return None
                if ids == [alias]:
                    break
                if ids:
                    self.status = {
                        **selection,
                        "status": "memory_fallback",
                        "reason": "unexpected_cpu_server_model_list",
                        "native_engine_started": False,
                        "model_request_sent": False,
                        "inference_verified": False,
                    }
                    self.stop()
                    return None
            except (OSError, ValueError, urllib.error.URLError, TimeoutError):
                pass
            self._sleep(0.25)
        else:
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": "cpu_server_start_timeout",
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            self.stop()
            return None

        post_load_memory = self._read_memory()
        post_load_available = post_load_memory.get("available_gb")
        if (
            post_load_memory.get("status") != "measured"
            or type(post_load_available) not in (int, float)
            or not math.isfinite(post_load_available)
            or post_load_available < 0
        ):
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": "post_load_memory_unknown",
                "post_load_available_gib": None,
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            self.stop()
            return None
        if post_load_available < RAM_FIXED_HEADROOM_GIB:
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": "post_load_memory_below_reserve",
                "post_load_available_gib": post_load_available,
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            self.stop()
            return None
        if self.process.poll() is not None:
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": "cpu_server_exited_before_profile",
                "post_load_available_gib": post_load_available,
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            self.stop()
            return None

        try:
            self._profile_dir = tempfile.TemporaryDirectory(prefix="ai-brain-cpu-profile-")
            self.profile_path = Path(self._profile_dir.name) / "runtime_profile.json"
            self.profile_path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "engine_id": "llama_cpp",
                        "model": alias,
                        # This is a post-load reserve; the selection floor above is
                        # the pre-start estimate and must not be reused here.
                        "min_available_gib": RAM_FIXED_HEADROOM_GIB,
                    }
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            self.status = {
                **selection,
                "status": "memory_fallback",
                "reason": f"cpu_profile_create_failed:{type(exc).__name__}",
                "native_engine_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            self.stop()
            return None

        self.status = {
            **selection,
            "status": "cpu_server_ready",
            "selected_api_model": alias,
            "native_engine_started": True,
            "server_ready_verified": True,
            "post_load_available_gib": post_load_available,
            "post_load_reserve_gib": RAM_FIXED_HEADROOM_GIB,
            "model_request_sent": False,
            "inference_verified": False,
        }
        return self.profile_path

    def stop(self) -> None:
        process = self.process
        self.process = None
        if process is not None:
            try:
                running = process.poll() is None
            except Exception:
                running = False
            if running:
                try:
                    process.terminate()
                except OSError:
                    pass
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        profile_dir = self._profile_dir
        self._profile_dir = None
        self.profile_path = None
        if profile_dir is not None:
            profile_dir.cleanup()
        if self.status.get("native_engine_started"):
            self.status = {
                **self.status,
                "native_engine_started": False,
                "status": "stopped",
            }
