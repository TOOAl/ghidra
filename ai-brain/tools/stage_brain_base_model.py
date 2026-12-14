#!/usr/bin/env python3
"""Stage the licensed Qwen3-0.6B base checkpoint for in-process local inference.

The source is a local HF-format snapshot (no network access). Only the base
checkpoint and tokenizer/configuration are copied; the experimental LoRA adapter
is intentionally excluded because its required behavioral checks failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.model_contract import (  # noqa: E402
    MODEL_CLASS,
    MODEL_FILES_SHA256,
    MODEL_FORMAT,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_SHA256,
    MODEL_TYPE,
)

MODEL_FILES = tuple(
    name
    for name in MODEL_FILES_SHA256
    if name not in {"model.safetensors", "LICENSE.txt"}
)


class StageError(RuntimeError):
    """A local model snapshot cannot be safely staged."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_hashed(source: Path, target: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        while True:
            block = incoming.read(1 << 20)
            if not block:
                break
            digest.update(block)
            outgoing.write(block)
    shutil.copystat(source, target, follow_symlinks=False)
    return digest.hexdigest()


def _source_file(source: Path, name: str) -> Path:
    for candidate in (source / name, source / "qwen3-split" / name):
        if candidate.is_symlink():
            raise StageError(f"refusing symbolic-link model input: {candidate}")
        if candidate.is_file():
            return candidate
    raise StageError(f"required model input is missing: {name}")


def _part_files(source: Path) -> list[Path]:
    candidates = sorted(
        (source / "qwen3-split").glob("model.safetensors.part.*"),
        key=lambda item: (
            int(item.name.rsplit(".", 1)[1])
            if item.name.rsplit(".", 1)[1].isdigit()
            else -1
        ),
    )
    if not candidates or any(
        path.is_symlink() or not path.is_file() for path in candidates
    ):
        raise StageError(
            "model.safetensors and a complete numbered part set are both missing"
        )
    suffixes = [int(path.name.rsplit(".", 1)[1]) for path in candidates]
    if suffixes != list(range(len(candidates))):
        raise StageError("model weight parts are not contiguous from part.00")
    return candidates


def stage_model(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
) -> Path:
    source_root = Path(source).expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise StageError(f"model source is not a directory: {source_root}")
    requested = Path(output).expanduser()
    if requested.name in {"", ".", ".."}:
        raise StageError("output must name a new model directory")
    output_path = requested.parent.resolve() / requested.name
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite model output: {output_path}")

    direct_weights = source_root / "model.safetensors"
    if direct_weights.is_symlink():
        raise StageError(f"refusing symbolic-link model weights: {direct_weights}")
    parts = [] if direct_weights.is_file() else _part_files(source_root)
    weight_bytes = (
        direct_weights.stat().st_size
        if direct_weights.is_file()
        else sum(p.stat().st_size for p in parts)
    )
    required_files: list[tuple[str, Path]] = []
    for name in MODEL_FILES:
        required_files.append((name, _source_file(source_root, name)))
    license_source = None
    for candidate in (source_root / "LICENSE", source_root / "qwen3-split" / "LICENSE"):
        if candidate.is_symlink():
            raise StageError(f"refusing symbolic-link license: {candidate}")
        if candidate.is_file():
            license_source = candidate
            break
    if license_source is None:
        raise StageError("Qwen3 base-model LICENSE file is missing")

    config = json.loads(
        _source_file(source_root, "config.json").read_text(encoding="utf-8")
    )
    if config.get("model_type") != MODEL_TYPE or MODEL_CLASS not in config.get(
        "architectures", []
    ):
        raise StageError("source config is not the pinned Qwen3ForCausalLM checkpoint")
    if weight_bytes <= 0:
        raise StageError("model weights are empty")
    reserve = 256 << 20
    space_probe = output_path.parent
    while not space_probe.exists():
        parent = space_probe.parent
        if parent == space_probe:
            raise StageError(
                "cannot find an existing directory for output volume: "
                f"{output_path.parent}"
            )
        space_probe = parent
    if not space_probe.is_dir():
        raise StageError(f"output path parent is not a directory: {space_probe}")
    try:
        available = shutil.disk_usage(space_probe).free
    except OSError as exc:
        raise StageError(f"cannot inspect output volume space: {exc}") from exc
    required = (
        weight_bytes
        + sum(path.stat().st_size for _, path in required_files)
        + license_source.stat().st_size
        + reserve
    )
    if available < required:
        raise StageError(
            f"insufficient output space: need {required:,} bytes including reserve; "
            f"available {available:,} bytes"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".brain-model-stage-", dir=str(output_path.parent)
    ) as temp_name:
        staging = Path(temp_name) / output_path.name
        staging.mkdir()
        if direct_weights.is_file():
            actual_weight_hash = _copy_hashed(
                direct_weights, staging / "model.safetensors"
            )
        else:
            digest = hashlib.sha256()
            with (staging / "model.safetensors").open("xb") as outgoing:
                for part in parts:
                    with part.open("rb") as incoming:
                        for block in iter(lambda: incoming.read(1 << 20), b""):
                            digest.update(block)
                            outgoing.write(block)
            actual_weight_hash = digest.hexdigest()
        if actual_weight_hash != MODEL_SHA256:
            raise StageError(
                "base checkpoint SHA-256 mismatch: "
                f"expected {MODEL_SHA256}, got {actual_weight_hash}"
            )

        file_hashes: dict[str, str] = {"model.safetensors": actual_weight_hash}
        for name, source_path in required_files:
            actual_hash = _copy_hashed(source_path, staging / name)
            if actual_hash != MODEL_FILES_SHA256[name]:
                raise StageError(
                    f"pinned model file SHA-256 mismatch for {name}: "
                    f"expected {MODEL_FILES_SHA256[name]}, got {actual_hash}"
                )
            file_hashes[name] = actual_hash
        license_hash = _copy_hashed(license_source, staging / "LICENSE.txt")
        if license_hash != MODEL_FILES_SHA256["LICENSE.txt"]:
            raise StageError(
                "pinned model license SHA-256 mismatch: "
                f"expected {MODEL_FILES_SHA256['LICENSE.txt']}, got {license_hash}"
            )
        file_hashes["LICENSE.txt"] = license_hash

        manifest: dict[str, Any] = {
            "format": MODEL_FORMAT,
            "model_id": MODEL_ID,
            "model_type": MODEL_TYPE,
            "model_class": MODEL_CLASS,
            "source_revision": MODEL_REVISION,
            "weights_file": "model.safetensors",
            "weights_sha256": actual_weight_hash,
            "adapter_included": False,
            "experimental_lora_included": False,
            "specialization": (
                "general base model; AI Brain vault grounding is "
                "supplied at inference time"
            ),
            "license_file": "LICENSE.txt",
            "license_spdx_id": "Apache-2.0",
            "files": file_hashes,
        }
        (staging / "BRAIN_MODEL_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_path)

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="local HF snapshot root; no download occurs",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new output path, usually models/brain_model",
    )
    args = parser.parse_args(argv)
    try:
        result = stage_model(args.source, args.output)
    except (OSError, ValueError, StageError, FileExistsError) as exc:
        print(f"[AI Brain] Base model staging failed: {exc}", file=sys.stderr)
        return 2
    print(f"[AI Brain] Qwen3 base checkpoint staged: {result}")
    print("[AI Brain] The failed experimental LoRA adapter was not included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
