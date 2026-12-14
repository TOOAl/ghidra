"""Direct, in-process CPU inference for the portable AI Brain.

The model is loaded from the external drive into this application process using
Transformers + PyTorch. This module does not launch a model server, open a model
socket, download weights, or use a host-installed Python runtime. A matching
``models/brain_model/BRAIN_MODEL_MANIFEST.json`` and local weight files are
required; adapter-only experimental checkpoints are deliberately ignored.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable

from .model_contract import (
    MANIFEST_NAME,
    MODEL_CLASS,
    MODEL_FILES_SHA256,
    MODEL_FORMAT,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_TYPE,
    MODEL_DIR_NAME,
    REQUIRED_MODEL_FILES,
)

GIB = 1024**3
DEFAULT_CONTEXT_TOKENS = 2048
DEFAULT_MAX_NEW_TOKENS = 384
MINIMUM_POST_LOAD_HEADROOM_GIB = 1.0
RAM_WEIGHT_MULTIPLIER = 2.5
RAM_FIXED_HEADROOM_GIB = 2.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_threads() -> int:
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, min(count, 8))


def _memory_observation() -> dict[str, Any]:
    try:
        from .host_probe import _detect_memory_gb

        result = _detect_memory_gb()
    except Exception as exc:  # host probe failures must fail closed
        return {"status": "unknown", "reason": type(exc).__name__}
    return result if isinstance(result, dict) else {"status": "unknown"}


def _model_paths(models_dir: Path) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """Resolve only the explicit base-model package, never an adapter-only folder."""
    root = models_dir / MODEL_DIR_NAME
    manifest_path = root / MANIFEST_NAME
    try:
        if root.is_symlink() or manifest_path.is_symlink():
            return None, None, "model_path_is_symlink"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None, "local_model_not_staged"
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, None, f"model_manifest_unreadable:{type(exc).__name__}"

    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != MODEL_FORMAT
        or manifest.get("model_type") != MODEL_TYPE
        or manifest.get("model_id") != MODEL_ID
        or manifest.get("model_class") != MODEL_CLASS
        or manifest.get("source_revision") != MODEL_REVISION
        or manifest.get("adapter_included") is not False
        or manifest.get("weights_file") != "model.safetensors"
        or manifest.get("weights_sha256") != MODEL_FILES_SHA256["model.safetensors"]
    ):
        return None, None, "model_manifest_contract_invalid"

    weight_name = manifest.get("weights_file")
    if not isinstance(weight_name, str) or Path(weight_name).name != weight_name:
        return None, None, "model_weights_path_invalid"
    files = manifest.get("files")
    if (
        not isinstance(files, dict)
        or not REQUIRED_MODEL_FILES.issubset(files)
        or files.get("model.safetensors") != MODEL_FILES_SHA256["model.safetensors"]
        or any(
            expected != MODEL_FILES_SHA256[name]
            for name, expected in files.items()
            if name in MODEL_FILES_SHA256
        )
    ):
        return None, None, "model_manifest_hash_contract_invalid"
    weights = root / weight_name
    required = tuple(REQUIRED_MODEL_FILES - {"model.safetensors"})
    try:
        resolved_root = root.resolve(strict=True)
        if not resolved_root.is_dir():
            return None, None, "model_directory_unavailable"
        for name in (*required, weight_name):
            path = root / name
            if path.is_symlink() or not path.is_file():
                return None, None, f"model_file_missing_or_unsafe:{name}"
            path.resolve(strict=True).relative_to(resolved_root)
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
        return None, None, f"model_files_invalid:{type(exc).__name__}"
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in config.get("architectures", []):
        return None, None, "model_config_not_qwen3_causal_lm"
    return root, manifest, None


def _required_memory_gib(model_bytes: int) -> float | None:
    if type(model_bytes) is not int or model_bytes <= 0:
        return None
    estimate = (model_bytes / GIB) * RAM_WEIGHT_MULTIPLIER + RAM_FIXED_HEADROOM_GIB
    return math.ceil(estimate * 4) / 4


class LocalTransformersRuntime:
    """Lazy CPU model loader and generator; all inference runs in-process."""

    def __init__(
        self,
        models_dir: str | os.PathLike[str],
        *,
        memory_reader: Callable[[], dict[str, Any]] = _memory_observation,
        model_loader: Callable[[Path], tuple[Any, Any]] | None = None,
        thread_count: int | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.memory_reader = memory_reader
        self.model_loader = model_loader or self._load_transformers_model
        self.thread_count = max(1, min(thread_count or _cpu_threads(), 8))
        self._lock = threading.RLock()
        self._model = None
        self._tokenizer = None
        self._model_root: Path | None = None
        self._manifest: dict[str, Any] | None = None
        self._status: dict[str, Any] = {
            "status": "not_started",
            "reason": "in_process_model_not_requested",
            "execution_mode": "in_process",
            "separate_model_server_required": False,
            "network_required": False,
            "model_loaded": False,
            "native_engine_started": False,
            "separate_process_started": False,
            "model_request_sent": False,
            "inference_verified": False,
        }

    def inspect(self) -> dict[str, Any]:
        """Check local files and RAM policy without importing or loading Torch."""
        model_root, manifest, error = _model_paths(self.models_dir)
        if error or model_root is None or manifest is None:
            return self._set_status(
                status="memory_fallback",
                reason=error or "local_model_unavailable",
                model_loaded=False,
                inference_verified=False,
            )

        weights = model_root / manifest["weights_file"]
        try:
            size = weights.stat().st_size
        except OSError as exc:
            return self._set_status(
                status="memory_fallback",
                reason=f"model_weights_unreadable:{type(exc).__name__}",
                model_loaded=False,
                inference_verified=False,
            )
        required = _required_memory_gib(size)
        memory = self.memory_reader()
        memory_observation = (
            {
                name: memory.get(name)
                for name in ("status", "reason", "method", "availability_basis")
            }
            if isinstance(memory, dict)
            else {"status": "unknown", "reason": "invalid_memory_observation"}
        )
        available = memory.get("available_gb") if isinstance(memory, dict) else None
        if (
            required is None
            or not isinstance(memory, dict)
            or memory.get("status") != "measured"
            or type(available) not in (int, float)
            or not math.isfinite(available)
            or available < required
        ):
            reason = "memory_unknown" if not isinstance(available, (int, float)) else "memory_below_model_floor"
            return self._set_status(
                status="memory_fallback",
                reason=reason,
                selected_model=manifest.get("model_id"),
                model_bytes=size,
                required_available_gib=required,
                available_gib=available,
                memory_observation=memory_observation,
                model_loaded=False,
                inference_verified=False,
            )

        dependencies = self._dependency_status()
        if not dependencies["available"]:
            return self._set_status(
                status="memory_fallback",
                reason="in_process_inference_dependencies_missing",
                missing_dependencies=dependencies["missing"],
                selected_model=manifest.get("model_id"),
                model_bytes=size,
                required_available_gib=required,
                available_gib=available,
                memory_observation=memory_observation,
                model_loaded=False,
                inference_verified=False,
            )

        return self._set_status(
            status="model_candidate_ready" if self._model is None else "model_loaded",
            reason=None,
            execution_mode="in_process",
            separate_model_server_required=False,
            network_required=False,
            selected_model=manifest.get("model_id"),
            model_path="models/brain_model",
            model_bytes=size,
            required_available_gib=required,
            available_gib=available,
            memory_observation=memory_observation,
            candidate_source=manifest.get("source_revision"),
            specialization="retrieval-grounded base model; experimental LoRA excluded",
            model_loaded=self._model is not None,
            inference_verified=bool(self._status.get("inference_verified")),
            backend="Transformers/PyTorch CPU",
        )

    @staticmethod
    def _dependency_status() -> dict[str, Any]:
        missing = [
            name
            for name in ("torch", "transformers", "safetensors")
            if importlib.util.find_spec(name) is None
        ]
        return {"available": not missing, "missing": missing}

    @staticmethod
    def _load_transformers_model(model_root: Path) -> tuple[Any, Any]:
        """Load only local files, CPU float32, with all hub/offline paths disabled."""
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(_cpu_threads())
        tokenizer = AutoTokenizer.from_pretrained(
            model_root,
            local_files_only=True,
            trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_root,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
        )
        model.to("cpu")
        model.eval()
        return model, tokenizer

    def _ensure_loaded(self) -> tuple[Any, Any, dict[str, Any]]:
        with self._lock:
            inspected = self.inspect()
            if inspected.get("status") == "memory_fallback":
                raise RuntimeError(str(inspected.get("reason") or "local_model_unavailable"))
            model_root, manifest, error = _model_paths(self.models_dir)
            if error or model_root is None or manifest is None:
                raise RuntimeError(error or "local_model_unavailable")
            if self._model is not None and self._tokenizer is not None and self._model_root == model_root:
                return self._model, self._tokenizer, inspected

            expected_files = manifest.get("files")
            if not isinstance(expected_files, dict):
                raise RuntimeError("model_manifest_hashes_missing")
            for name, expected in expected_files.items():
                if not isinstance(name, str) or Path(name).name != name or not isinstance(expected, str):
                    raise RuntimeError("model_manifest_hash_entry_invalid")
                path = model_root / name
                if path.is_symlink() or not path.is_file() or _sha256(path) != expected:
                    raise RuntimeError(f"model_hash_mismatch:{name}")

            self._status = {
                **inspected,
                "status": "loading_in_process",
                "model_loaded": False,
                "inference_verified": False,
            }
            try:
                model, tokenizer = self.model_loader(model_root)
            except Exception as exc:
                self._status = {
                    **inspected,
                    "status": "memory_fallback",
                    "reason": f"in_process_model_load_failed:{type(exc).__name__}",
                    "model_loaded": False,
                    "inference_verified": False,
                }
                raise RuntimeError(self._status["reason"]) from exc
            self._model = model
            self._tokenizer = tokenizer
            self._model_root = model_root
            self._manifest = manifest
            self._status = {
                **inspected,
                "status": "model_loaded",
                "reason": None,
                "model_loaded": True,
                "native_engine_started": True,
                "separate_process_started": False,
                "model_request_sent": False,
                "inference_verified": False,
            }
            return model, tokenizer, self._status

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise ValueError("max_new_tokens must be between 1 and 1024")
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be finite and between 0 and 2")
        normalized: list[dict[str, str]] = []
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str)
                or len(message["content"]) > 50000
            ):
                raise ValueError("message must have a supported role and bounded text content")
            normalized.append({"role": message["role"], "content": message["content"]})

        model, tokenizer, model_status = self._ensure_loaded()
        try:
            prompt = tokenizer.apply_chat_template(
                normalized,
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=DEFAULT_CONTEXT_TOKENS - max_new_tokens,
            )
            import torch

            with self._lock:
                self._status = {
                    **self._status,
                    "model_request_sent": True,
                    "native_engine_started": True,
                    "separate_process_started": False,
                }
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(float(temperature), 1e-5),
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prompt_tokens = int(encoded["input_ids"].shape[-1])
            new_tokens = generated[0, prompt_tokens:]
            reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as exc:
            with self._lock:
                self._status = {
                    **self._status,
                    "status": "memory_fallback",
                    "reason": f"in_process_inference_failed:{type(exc).__name__}",
                    "inference_verified": False,
                }
            raise RuntimeError(self._status["reason"]) from exc

        if not reply:
            raise RuntimeError("in_process_model_returned_empty_response")
        with self._lock:
            self._status = {
                **model_status,
                "status": "inference_response_observed",
                "reason": None,
                "model_loaded": True,
                "native_engine_started": True,
                "separate_process_started": False,
                "model_request_sent": True,
                "inference_verified": True,
                "request_observation": {
                    "status": "nonempty_response_received_in_process",
                    "semantic_correctness_verified": False,
                },
            }
        return {
            "text": reply,
            "model": model_status.get("selected_model"),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": int(new_tokens.shape[-1]),
            "execution_mode": "in_process",
            "inference_verified": True,
            "semantic_correctness_verified": False,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            previous = dict(self._status)
        current = self.inspect()
        if previous.get("inference_verified"):
            current["inference_verified"] = True
            current["request_observation"] = previous.get("request_observation")
            if previous.get("status") == "inference_response_observed":
                current["status"] = previous["status"]
        return current

    def _set_status(self, **values: Any) -> dict[str, Any]:
        with self._lock:
            self._status = {
                **self._status,
                "execution_mode": "in_process",
                "separate_model_server_required": False,
                "separate_process_started": False,
                "native_engine_started": self._model is not None,
                "network_required": False,
                "model_request_sent": bool(self._status.get("model_request_sent")),
                **values,
            }
            return dict(self._status)

    def close(self) -> None:
        """Release model references on graceful UI shutdown."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._model_root = None
            self._manifest = None
            self._status = {
                **self._status,
                "status": "stopped",
                "model_loaded": False,
                "native_engine_started": False,
                "separate_process_started": False,
            }
