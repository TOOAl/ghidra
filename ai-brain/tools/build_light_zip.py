#!/usr/bin/env python3
"""Build a reproducible source-only LIGHT ZIP without copying personal runtime data.

This archive contains launchers, application source, build requirements, static
UI assets, tests, and portable documentation. It excludes state/, models/, vault/,
data/, caches, vendor wheels, unrelated analysis samples, and nested repositories.
Only the small synthetic Ghidra smoke fixture is included as a build-time test input.
It is not a full portable migration or a finished external-drive package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import zipfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("brain_engine", "tests", "tools", "web", "data_pipelines")
ROOT_FILES = (
    "portable_launcher.py",
    "launch_brain.py",
    "run_brain.py",
    "start_brain.sh",
    "start_brain.bat",
    "start_windows.bat",
    "start_mac_linux.sh",
    "setup_portable.sh",
    "setup_portable.bat",
    "requirements.txt",
    "requirements-cpu.txt",
    "requirements-build.txt",
    "requirements-portable-inference.txt",
    "requirements-ghidra-worker.txt",
    "AI_Brain.spec",
    "PORTABLE_BEGINNER_GUIDE.md",
    "RUNTIME_SAFETY.md",
    "ACCEPTANCE_REVIEW.md",
    "research/STARTUP_CONTRACT.md",
)
EXPLICIT_FILES = (
    "config/brain_config.json",
    "evaluation/language_forge_acceptance_v2.json",
    "tests/fixtures/ghidra_smoke.elf",
)
REQUIRED_FILES = frozenset(
    {
        "portable_launcher.py",
        "run_brain.py",
        "start_brain.sh",
        "start_brain.bat",
        "start_windows.bat",
        "start_mac_linux.sh",
        "requirements-build.txt",
        "requirements-portable-inference.txt",
        "requirements-ghidra-worker.txt",
        "PORTABLE_BEGINNER_GUIDE.md",
        *EXPLICIT_FILES,
    }
)
SUFFIXES_BY_ROOT = {
    "brain_engine": {".py", ".json", ".md", ".txt", ".html", ".css", ".js"},
    "tests": {".py"},
    "tools": {".py", ".sh", ".bat", ".ps1", ".md", ".txt"},
    "web": {".html", ".css", ".js", ".jpg", ".jpeg", ".png", ".svg"},
    "data_pipelines": {".py", ".md"},
}
# These tests contain deliberately fake credential strings and are not needed to build.
EXCLUDED_FILES = frozenset({"tests/test_secret_scan.py"})
EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "__pycache__",
        "state",
        "models",
        "vault",
        "data",
        "vendor",
        "runtime",
        "brain_knowledge",
        "brain_snapshots",
        "specimens",
        "skills",
        "research",
        "results",
        "fixtures",
    }
)
MAX_SOURCE_FILE_BYTES = 16 << 20
MAX_PAYLOAD_BYTES = 128 << 20
ARCHIVE_RESERVE_BYTES = 256 << 20

README = """AI Brain Portable LIGHT — source-only build kit

This ZIP contains the current launchers, application source, native build tools,
pinned build requirement files, static web UI, and documentation. It contains NO
personal or mutable runtime data: state/, models/, vault/, data/, caches, vendor
wheels, unrelated analysis samples, or nested repositories are excluded. The only
binary is the tiny, harmless tests/fixtures/ghidra_smoke.elf used by Ghidra's build
smoke test.

This ZIP is not the finished external-drive package. It has no model weights,
native app binaries, bundled Python, or private memories. A build PC needs Python
3.11, internet access for pinned public dependencies, and enough free disk space.
Each target OS must build its own app and Ghidra runtime. Read
PORTABLE_BEGINNER_GUIDE.md for a generic safety and verification checklist.

BUNDLE_MANIFEST.json records the SHA-256 and size of each bundled file. Personal
state remains on the user's own computer; do not upload it to GitHub or Drive.
"""


def _excluded(rel: Path) -> bool:
    return any(part in EXCLUDED_PARTS for part in rel.parts)


def _checked_source_path(base: Path, relative: str) -> Path:
    """Reject symlinks in every path component of an explicit allow-listed file."""
    path = base
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"source symlink is not packaged: {relative}")
    return path


def _source_files(root: Path | None = None) -> list[Path]:
    """Enumerate only allow-listed source/text assets; reject source symlinks."""
    base = (root or ROOT).resolve()
    selected: dict[str, Path] = {}

    for dir_name in SOURCE_DIRS:
        source_dir = base / dir_name
        if not source_dir.exists():
            continue
        if source_dir.is_symlink():
            raise ValueError(f"source directory is a symlink: {source_dir}")
        suffixes = SUFFIXES_BY_ROOT[dir_name]
        for item in sorted(source_dir.rglob("*")):
            rel = item.relative_to(base)
            if _excluded(rel):
                continue
            if item.is_symlink():
                raise ValueError(f"source symlink is not packaged: {rel.as_posix()}")
            if (
                item.is_file()
                and item.suffix.lower() in suffixes
                and rel.as_posix() not in EXCLUDED_FILES
            ):
                selected[rel.as_posix()] = item

    missing = []
    for rel_name in (*ROOT_FILES, *EXPLICIT_FILES):
        source = _checked_source_path(base, rel_name)
        if not source.exists():
            if rel_name in REQUIRED_FILES:
                missing.append(rel_name)
            continue
        if not source.is_file():
            raise ValueError(f"expected a regular source file: {rel_name}")
        selected[rel_name] = source
    if missing:
        raise FileNotFoundError(
            "required launcher files missing: " + ", ".join(missing)
        )
    return [selected[name] for name in sorted(selected)]


def _nearest_existing_directory(path: Path) -> Path:
    probe = path
    while not probe.is_dir() and probe != probe.parent:
        probe = probe.parent
    if not probe.is_dir():
        raise OSError(f"cannot locate an existing output volume for {path}")
    return probe


def _preflight(output: Path, payload_bytes: int) -> None:
    volume = _nearest_existing_directory(output.parent)
    required = payload_bytes + ARCHIVE_RESERVE_BYTES
    free = shutil.disk_usage(volume).free
    print(
        f"space preflight: source {payload_bytes:,} B + "
        f"reserve {ARCHIVE_RESERVE_BYTES:,} B = {required:,} B; "
        f"{volume} has {free:,} B free"
    )
    if free < required:
        raise OSError(
            f"insufficient space; refusing to create archive ({required:,} B required)"
        )


def _validate_output(output: Path, root: Path) -> Path:
    if output.is_symlink():
        raise ValueError(f"output path is a symlink: {output}")
    output = output.expanduser().resolve()
    base = root.resolve()
    if output == base or base in output.parents:
        raise ValueError("archive output must be outside the source tree")
    if output.suffix.lower() != ".zip":
        raise ValueError("output filename must end in .zip")
    if not output.parent.is_dir():
        raise FileNotFoundError(
            f"output parent directory does not exist: {output.parent}"
        )
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    return output


def _read_stable_source(path: Path) -> tuple[bytes, os.stat_result]:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"source must remain a regular non-symlink file: {path}")
    if before.st_size > MAX_SOURCE_FILE_BYTES:
        raise ValueError(f"source file exceeds the per-file LIGHT limit: {path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        if identity != (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mtime_ns,
        ):
            raise OSError(f"source changed before it could be read: {path}")
        with os.fdopen(fd, "rb") as source:
            fd = -1
            data = source.read()
    finally:
        if fd >= 0:
            os.close(fd)

    after = path.lstat()
    if stat.S_ISLNK(after.st_mode) or identity != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise OSError(f"source changed while it was being read: {path}")
    if len(data) != before.st_size:
        raise OSError(f"short read while packaging source: {path}")
    return data, before


def build_archive(output: Path) -> tuple[int, str]:
    """Create a new source-only ZIP, never overwriting an existing path."""
    output = _validate_output(output, ROOT)
    sources = _source_files(ROOT)
    payload_bytes = sum(path.stat().st_size for path in sources)
    if payload_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"source payload exceeds the {MAX_PAYLOAD_BYTES:,} B LIGHT limit: "
            f"{payload_bytes:,} B"
        )
    _preflight(output, payload_bytes)

    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    manifest_files = []
    try:
        with os.fdopen(fd, "w+b") as stream:
            with zipfile.ZipFile(
                stream,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                for source in sources:
                    rel_name = source.relative_to(ROOT).as_posix()
                    content, before = _read_stable_source(source)
                    archive.writestr(rel_name, content)
                    manifest_files.append(
                        {
                            "path": rel_name,
                            "size": before.st_size,
                            "sha256": hashlib.sha256(content).hexdigest(),
                        }
                    )
                archive.writestr("README_PORTABLE.txt", README.encode("utf-8"))
                manifest = {
                    "format": 1,
                    "kind": "source-only-light",
                    "excluded": [
                        "state/",
                        "models/",
                        "vault/",
                        "data/",
                        ".cache/",
                        "vendor/",
                        "unrelated analysis samples",
                        "nested repositories",
                        "non-smoke binary fixtures",
                    ],
                    "files": manifest_files,
                }
                archive.writestr(
                    "BUNDLE_MANIFEST.json",
                    json.dumps(
                        manifest,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    ).encode("utf-8"),
                )
        with zipfile.ZipFile(output, "r") as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise OSError(f"ZIP CRC check failed for member: {bad_member}")
        digest = hashlib.sha256()
        with output.open("rb") as archive_file:
            for chunk in iter(lambda: archive_file.read(1 << 20), b""):
                digest.update(chunk)
        return len(manifest_files), digest.hexdigest()
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        help="new ZIP output path; existing files are never replaced",
    )
    args = parser.parse_args(argv)
    try:
        count, digest = build_archive(Path(args.output))
    except (OSError, ValueError) as exc:
        print(f"[refused] {exc}", file=sys.stderr)
        return 2
    output = Path(args.output).expanduser().resolve()
    print(f"created source-only LIGHT bundle: {output}")
    print(
        f"source files: {count}; archive bytes: {output.stat().st_size:,}; "
        f"SHA-256: {digest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
