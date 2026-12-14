#!/usr/bin/env python3
"""Verify one native partial build and export only its app/runtime directories."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

PLATFORM_PREFIX = {
    "windows": "windows-",
    "macos": "macos-",
    "linux": "linux-",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export(
    package: Path, source_root: Path, platform_label: str, output: Path
) -> dict[str, object]:
    source_root = source_root.resolve(strict=True)
    package = package.resolve(strict=True)
    import sys

    sys.path.insert(0, str(source_root))
    from tools.assemble_external_drive import verify_external_drive

    verification = verify_external_drive(package, verify_shared_data=True)
    if verification.get("ok") is not True:
        raise ValueError("native partial package failed full manifest verification")
    manifest_path = package / "EXTERNAL_DRIVE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    app_targets = manifest.get("app_targets")
    runtime_targets = manifest.get("ghidra_targets")
    if (
        not isinstance(app_targets, list)
        or len(app_targets) != 1
        or runtime_targets != app_targets
    ):
        raise ValueError("native build must contain exactly one matching target")
    target = app_targets[0]
    if not isinstance(target, str) or not target.startswith(
        PLATFORM_PREFIX[platform_label]
    ):
        raise ValueError(
            f"runner label {platform_label!r} does not match built target {target!r}"
        )
    if platform_label == "windows" and target != "windows-x86_64":
        raise ValueError("the release requires the Windows x86_64 target")
    app = package / "apps" / target / "AI_Brain"
    runtime = package / "runtime" / "ghidra" / target
    app_manifest = app / "PORTABLE_BUILD_MANIFEST.json"
    runtime_manifest = runtime / "GHIDRA_RUNTIME_MANIFEST.json"
    if not app_manifest.is_file() or not runtime_manifest.is_file():
        raise ValueError("native app or Ghidra manifest is missing")

    output = output.expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite native artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "platform": platform_label,
        "target": target,
        "app_manifest_sha256": sha256(app_manifest),
        "ghidra_manifest_sha256": sha256(runtime_manifest),
        "partial_drive_manifest_sha256": sha256(manifest_path),
        "model_id": manifest.get("shared_model", {}).get("model_id"),
        "model_revision": manifest.get("shared_model", {}).get("source_revision"),
    }
    marker_bytes = (json.dumps(marker, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    with tarfile.open(
        output, mode="w:gz", compresslevel=1, format=tarfile.PAX_FORMAT
    ) as archive:
        archive.add(app, arcname=f"apps/{target}/AI_Brain", recursive=True)
        archive.add(runtime, arcname=f"runtime/ghidra/{target}", recursive=True)
        archive.add(manifest_path, arcname="metadata/partial_drive_manifest.json")
        info = tarfile.TarInfo("metadata/native-target.json")
        info.size = len(marker_bytes)
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(marker_bytes))
    return {
        **marker,
        "artifact": str(output.resolve()),
        "artifact_bytes": output.stat().st_size,
        "app_manifest_bytes": app_manifest.stat().st_size,
        "ghidra_manifest_bytes": runtime_manifest.stat().st_size,
        "native_smokes_passed": True,
        "private_shared_data_uploaded": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--platform", choices=sorted(PLATFORM_PREFIX), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                export(args.package, args.source_root, args.platform, args.output),
                ensure_ascii=False,
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"[AI Brain native artifact] Refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
