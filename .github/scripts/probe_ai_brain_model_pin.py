#!/usr/bin/env python3
"""Read public Qwen3 Hub metadata and hash its small pinned-model files."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request

MODEL_ID = "Qwen/Qwen3-0.6B"
SMALL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "merges.txt",
    "vocab.json",
    "LICENSE",
)
MAX_SMALL_FILE_BYTES = 32 << 20
USER_AGENT = "AI-Brain-public-model-pin-probe/1.0"


def _annotation_escape(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _get_json(url: str) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Hub model metadata response is not a JSON object")
    return payload


def _download_small_file(revision: str, filename: str) -> tuple[int, str]:
    encoded = urllib.parse.quote(filename, safe="/")
    url = (
        f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{encoded}?download=true"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        while block := response.read(1 << 20):
            size += len(block)
            if size > MAX_SMALL_FILE_BYTES:
                raise ValueError(
                    f"unexpectedly large non-weight model file: {filename}"
                )
            digest.update(block)
    return size, digest.hexdigest()


def probe() -> dict[str, object]:
    api_url = f"https://huggingface.co/api/models/{MODEL_ID}?blobs=true"
    info = _get_json(api_url)
    revision = info.get("sha")
    siblings = info.get("siblings")
    if not isinstance(revision, str) or len(revision) != 40:
        raise ValueError("Hub did not return a full immutable model revision")
    if not isinstance(siblings, list):
        raise ValueError("Hub response omitted the model file inventory")
    by_name = {
        item.get("rfilename"): item
        for item in siblings
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
    }
    if "model.safetensors" not in by_name:
        raise ValueError("the pinned Qwen3 repo no longer contains model.safetensors")
    weight = by_name["model.safetensors"]
    lfs = weight.get("lfs") if isinstance(weight, dict) else None
    if not isinstance(lfs, dict):
        raise ValueError("Hub did not expose the weight file's LFS SHA-256")
    weight_sha256 = lfs.get("sha256")
    if not isinstance(weight_sha256, str):
        oid = lfs.get("oid")
        if isinstance(oid, str) and oid.startswith("sha256:"):
            weight_sha256 = oid.split(":", 1)[1]
    if not isinstance(weight_sha256, str) or len(weight_sha256) != 64:
        raise ValueError("Hub returned an invalid weight-file SHA-256")
    weight_size = weight.get("size", lfs.get("size"))
    if not isinstance(weight_size, int) or weight_size <= 0:
        raise ValueError("Hub returned an invalid model weight size")

    files: dict[str, dict[str, object]] = {
        "model.safetensors": {
            "bytes": weight_size,
            "sha256": weight_sha256,
        }
    }
    for filename in SMALL_FILES:
        if filename not in by_name:
            continue
        size, digest = _download_small_file(revision, filename)
        key = "LICENSE.txt" if filename == "LICENSE" else filename
        files[key] = {"bytes": size, "sha256": digest}

    # A raw HF snapshot supplies LICENSE; the staging tool stores it as LICENSE.txt.
    required = {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "merges.txt",
        "vocab.json",
        "LICENSE.txt",
    }
    missing = sorted(required - set(files))
    if missing:
        raise ValueError(
            "required pinned model files are missing: " + ", ".join(missing)
        )
    return {
        "model_id": MODEL_ID,
        "revision": revision,
        "files": files,
        "license_source_name": "LICENSE",
    }


def main() -> int:
    try:
        result = probe()
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
        message = _annotation_escape(f"Qwen3 public model pin probe failed: {exc}")
        print(f"::error title=Qwen3 model pin probe::{message}")
        return 1
    serialized = json.dumps(
        result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    print(f"::notice title=Qwen3 public model pin::{_annotation_escape(serialized)}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
