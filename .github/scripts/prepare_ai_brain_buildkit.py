#!/usr/bin/env python3
"""Verify and safely unpack the clean AI Brain native-build source kit."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

FORBIDDEN_PARTS = {
    "state",
    "models",
    "vault",
    "data",
    ".cache",
    "vendor",
    "runtime",
    "specimens",
}
REQUIRED = {
    "PORTABLE_BEGINNER_GUIDE.md",
    "requirements-build.txt",
    "requirements-ghidra-worker.txt",
    "requirements-portable-inference.txt",
    "tools/assemble_external_drive.py",
    "tools/build_external_drive_package.py",
    "tools/build_frozen_app.py",
    "tools/package_ghidra_runtime.py",
    "tools/stage_brain_base_model.py",
    "config/brain_config.json",
    "evaluation/language_forge_acceptance_v2.json",
    "tests/fixtures/ghidra_smoke.elf",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_relative(raw: str) -> Path:
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError(f"unsafe ZIP path: {raw!r}")
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or any(":" in part for part in posix.parts)
    ):
        raise ValueError(f"unsafe ZIP path: {raw!r}")
    return Path(*posix.parts)


def prepare(archive_path: Path, destination: Path) -> dict[str, object]:
    archive_path = archive_path.resolve(strict=True)
    sidecar = Path(str(archive_path) + ".sha256")
    expected_line = sidecar.read_text(encoding="ascii").strip().split()
    archive_bytes = archive_path.read_bytes()
    actual_sha = sha256_bytes(archive_bytes)
    if len(expected_line) < 2 or expected_line[0].lower() != actual_sha:
        raise ValueError("build-kit ZIP does not match its SHA-256 sidecar")
    if expected_line[1] != archive_path.name:
        raise ValueError("build-kit SHA-256 sidecar names a different ZIP")
    destination = destination.expanduser()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite build directory: {destination}")
    destination.mkdir(parents=True)

    try:
        with zipfile.ZipFile(archive_path) as bundle:
            bad_member = bundle.testzip()
            if bad_member is not None:
                raise ValueError(f"ZIP CRC check failed: {bad_member}")
            names = set(bundle.namelist())
            manifest = json.loads(bundle.read("BUNDLE_MANIFEST.json"))
            if manifest.get("kind") != "source-only-light":
                raise ValueError("unexpected build-kit archive kind")
            entries = manifest.get("files")
            if not isinstance(entries, list):
                raise ValueError("build-kit manifest has no file inventory")
            expected_paths: set[str] = set()
            for entry in entries:
                relative = entry.get("path") if isinstance(entry, dict) else None
                if not isinstance(relative, str) or relative in expected_paths:
                    raise ValueError("invalid or duplicate build-kit manifest path")
                safe_relative(relative)
                expected_paths.add(relative)
                content = bundle.read(relative)
                if len(content) != entry.get("size"):
                    raise ValueError(f"build-kit size mismatch: {relative}")
                if sha256_bytes(content) != entry.get("sha256"):
                    raise ValueError(f"build-kit file hash mismatch: {relative}")
            if not REQUIRED.issubset(expected_paths):
                raise ValueError(
                    "build kit is missing required inputs: "
                    + ", ".join(sorted(REQUIRED - expected_paths))
                )
            if not expected_paths.issubset(names):
                raise ValueError("build-kit manifest lists missing ZIP members")
            forbidden = [
                name
                for name in names
                if FORBIDDEN_PARTS.intersection(PurePosixPath(name).parts)
            ]
            if forbidden:
                raise ValueError(
                    "refusing a build kit containing personal/runtime data paths: "
                    + ", ".join(sorted(forbidden)[:8])
                )
            binaries = sorted(
                name
                for name in names
                if PurePosixPath(name).suffix.lower()
                in {".exe", ".gguf", ".safetensors", ".onnx"}
            )
            if binaries:
                raise ValueError(
                    "build kit unexpectedly contains executable/model payloads: "
                    + ", ".join(binaries[:8])
                )

            for info in bundle.infolist():
                relative = safe_relative(info.filename)
                target = destination / relative
                mode = info.external_attr >> 16
                file_type = stat.S_IFMT(mode)
                if stat.S_ISLNK(mode) or file_type not in {
                    0,
                    stat.S_IFREG,
                    stat.S_IFDIR,
                }:
                    raise ValueError(f"unsafe special ZIP member: {info.filename}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1 << 20)
                if mode:
                    try:
                        target.chmod(mode & 0o777)
                    except OSError:
                        pass
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return {
        "archive": archive_path.name,
        "sha256": actual_sha,
        "source_files": len(expected_paths),
        "destination": str(destination.resolve()),
        "private_data_paths": "none",
        "crc_and_file_hashes": "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.archive, args.destination), indent=2))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(2, f"[AI Brain build kit] Refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
