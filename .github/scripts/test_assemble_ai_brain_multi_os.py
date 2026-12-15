"""Tests for validating native artifacts with directory symlinks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("assemble_ai_brain_multi_os.py")
SPEC = importlib.util.spec_from_file_location("multi_os_assembler", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
assembler = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = assembler
SPEC.loader.exec_module(assembler)


def _file_entry(root: Path, relative: str, category: str) -> dict[str, object]:
    path = root / relative
    payload = path.read_bytes()
    return {
        "path": relative,
        "category": category,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_native_manifest_verifier_accepts_directory_symlink(tmp_path):
    root = tmp_path / "native"
    resources = root / "apps" / "macos-x86_64" / "AI_Brain" / "Resources"
    resources.mkdir(parents=True)
    (resources / "fixture.txt").write_text("framework", encoding="utf-8")
    version = (
        root
        / "apps"
        / "macos-x86_64"
        / "AI_Brain"
        / "Versions"
        / "3.11"
    )
    version.mkdir(parents=True)
    link = version / "Resources"
    try:
        link.symlink_to("../../Resources", target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    assembler._verify_native_manifest_entry(
        root,
        {
            "path": "apps/macos-x86_64/AI_Brain/Versions/3.11/Resources",
            "entry_type": "directory_symlink",
            "symlink_target": "../../Resources",
        },
        label="native artifact",
    )

    with pytest.raises(ValueError, match="claims file hashes"):
        assembler._verify_native_manifest_entry(
            root,
            {
                "path": "apps/macos-x86_64/AI_Brain/Versions/3.11/Resources",
                "entry_type": "directory_symlink",
                "symlink_target": "../../Resources",
                "bytes": 1,
                "sha256": "not-a-file-hash",
            },
            label="native artifact",
        )


def test_finished_tar_verifier_accepts_directory_symlink(tmp_path):
    deliverable = tmp_path / "deliverable"
    app = deliverable / "apps" / "macos-x86_64" / "AI_Brain"
    resources = app / "_internal" / "Python.framework" / "Resources"
    resources.mkdir(parents=True)
    (resources / "fixture.txt").write_text("framework", encoding="utf-8")
    version = app / "_internal" / "Python.framework" / "Versions" / "3.11"
    version.mkdir(parents=True)
    link = version / "Resources"
    try:
        link.symlink_to("../../Resources", target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    guide = deliverable / "PORTABLE_BEGINNER_GUIDE.md"
    guide.write_text("Korean guide fixture", encoding="utf-8")
    files = [
        _file_entry(
            deliverable,
            "apps/macos-x86_64/AI_Brain/_internal/Python.framework/Resources/fixture.txt",
            "native_app",
        ),
        {
            "path": (
                "apps/macos-x86_64/AI_Brain/_internal/Python.framework/"
                "Versions/3.11/Resources"
            ),
            "category": "native_app",
            "entry_type": "directory_symlink",
            "symlink_target": "../../Resources",
        },
        _file_entry(deliverable, "PORTABLE_BEGINNER_GUIDE.md", "drive_launcher"),
    ]
    manifest = {"files": files}
    (deliverable / "EXTERNAL_DRIVE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )

    archive = tmp_path / "AI_Brain_Portable.tar.gz"
    with tarfile.open(archive, mode="w:gz", format=tarfile.PAX_FORMAT) as output:
        output.add(deliverable, arcname="AI_Brain_Portable", recursive=True)

    assert assembler._verify_package_tar(archive, deliverable, manifest) == len(files)


def test_exfat_outer_package_keeps_posix_archive_as_regular_files(tmp_path):
    deliverable = tmp_path / "deliverable"
    payload = deliverable / "native_payloads" / "linux-x86_64.tar.gz"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"verified nested native archive")
    sidecar = Path(str(payload) + ".sha256")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    sidecar.write_text(f"{digest}  {payload.name}" + chr(10), encoding="ascii")
    guide = deliverable / "PORTABLE_BEGINNER_GUIDE.md"
    guide.write_text("Korean guide fixture", encoding="utf-8")
    files = [
        _file_entry(
            deliverable,
            "native_payloads/linux-x86_64.tar.gz",
            "native_payload_archive",
        ),
        _file_entry(
            deliverable,
            "native_payloads/linux-x86_64.tar.gz.sha256",
            "native_payload_archive",
        ),
        _file_entry(deliverable, "PORTABLE_BEGINNER_GUIDE.md", "drive_launcher"),
    ]
    manifest = {
        "storage_layout": "exfat-local-cache-v1",
        "native_payloads": {
            "linux-x86_64": {
                "archive": "native_payloads/linux-x86_64.tar.gz",
                "sha256_file": "native_payloads/linux-x86_64.tar.gz.sha256",
                "bytes": payload.stat().st_size,
                "sha256": digest,
            }
        },
        "files": files,
    }
    (deliverable / "EXTERNAL_DRIVE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True) + chr(10), encoding="utf-8"
    )

    archive = tmp_path / "AI_Brain_Portable.tar.gz"
    with tarfile.open(archive, mode="w:gz", format=tarfile.PAX_FORMAT) as output:
        output.add(deliverable, arcname="AI_Brain_Portable", recursive=True)

    assert assembler._verify_package_tar(archive, deliverable, manifest) == len(files)


def test_exfat_outer_manifest_rejects_a_symlink_entry(tmp_path):
    deliverable = tmp_path / "deliverable"
    deliverable.mkdir()
    target = deliverable / "target.txt"
    target.write_text("payload", encoding="utf-8")
    link = deliverable / "link.txt"
    try:
        link.symlink_to("target.txt")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    guide = deliverable / "PORTABLE_BEGINNER_GUIDE.md"
    guide.write_text("Korean guide fixture", encoding="utf-8")
    files = [
        _file_entry(deliverable, "target.txt", "drive_launcher"),
        {
            "path": "link.txt",
            "category": "drive_launcher",
            "symlink_target": "target.txt",
            "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        _file_entry(deliverable, "PORTABLE_BEGINNER_GUIDE.md", "drive_launcher"),
    ]
    manifest = {"storage_layout": "exfat-local-cache-v1", "files": files}
    (deliverable / "EXTERNAL_DRIVE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True) + chr(10), encoding="utf-8"
    )
    archive = tmp_path / "AI_Brain_Portable.tar.gz"
    with tarfile.open(archive, mode="w:gz", format=tarfile.PAX_FORMAT) as output:
        output.add(deliverable, arcname="AI_Brain_Portable", recursive=True)

    with pytest.raises(ValueError, match="exFAT outer package cannot contain symlink"):
        assembler._verify_package_tar(archive, deliverable, manifest)


def test_finished_tar_verifier_resolves_chained_directory_symlinks(tmp_path):
    deliverable = tmp_path / "deliverable"
    app = deliverable / "apps" / "macos-x86_64" / "AI_Brain"
    framework = app / "_internal" / "Python.framework"
    resources = framework / "Versions" / "3.11" / "Resources"
    resources.mkdir(parents=True)
    (resources / "fixture.txt").write_text("framework", encoding="utf-8")
    python_binary = framework / "Versions" / "3.11" / "Python"
    python_binary.write_bytes(b"framework python binary")
    current = framework / "Versions" / "Current"
    top_level_resources = framework / "Resources"
    python_link = framework / "Python"
    try:
        current.symlink_to("3.11", target_is_directory=True)
        top_level_resources.symlink_to(
            "Versions/Current/Resources", target_is_directory=True
        )
        python_link.symlink_to("Versions/Current/Python")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    guide = deliverable / "PORTABLE_BEGINNER_GUIDE.md"
    guide.write_text("Korean guide fixture", encoding="utf-8")
    python_file_entry = _file_entry(
        deliverable,
        "apps/macos-x86_64/AI_Brain/_internal/Python.framework/"
        "Versions/3.11/Python",
        "native_app",
    )
    python_symlink_entry = {
        **python_file_entry,
        "path": "apps/macos-x86_64/AI_Brain/_internal/Python.framework/Python",
        "symlink_target": "Versions/Current/Python",
    }
    files = [
        _file_entry(
            deliverable,
            "apps/macos-x86_64/AI_Brain/_internal/Python.framework/"
            "Versions/3.11/Resources/fixture.txt",
            "native_app",
        ),
        python_file_entry,
        python_symlink_entry,
        {
            "path": (
                "apps/macos-x86_64/AI_Brain/_internal/Python.framework/"
                "Versions/Current"
            ),
            "category": "native_app",
            "entry_type": "directory_symlink",
            "symlink_target": "3.11",
        },
        {
            "path": (
                "apps/macos-x86_64/AI_Brain/_internal/Python.framework/Resources"
            ),
            "category": "native_app",
            "entry_type": "directory_symlink",
            "symlink_target": "Versions/Current/Resources",
        },
        _file_entry(deliverable, "PORTABLE_BEGINNER_GUIDE.md", "drive_launcher"),
    ]
    manifest = {"files": files}
    (deliverable / "EXTERNAL_DRIVE_MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )

    archive = tmp_path / "AI_Brain_Portable.tar.gz"
    with tarfile.open(archive, mode="w:gz", format=tarfile.PAX_FORMAT) as output:
        output.add(deliverable, arcname="AI_Brain_Portable", recursive=True)

    assert assembler._verify_package_tar(archive, deliverable, manifest) == len(files)
