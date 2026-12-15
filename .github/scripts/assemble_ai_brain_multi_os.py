#!/usr/bin/env python3
"""Assemble a clean multi-OS package from native GitHub runner artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

EXPECTED_PLATFORMS = {"windows", "macos", "linux"}
MAX_ARTIFACT_BYTES = 24 << 30


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(prefix: str, candidate: PurePosixPath) -> bool:
    base = PurePosixPath(prefix)
    return candidate == base or base in candidate.parents


def _validate_member_name(raw: str) -> PurePosixPath:
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError(f"unsafe native artifact path: {raw!r}")
    relative = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if (
        relative.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in relative.parts
        or any(":" in part for part in relative.parts)
    ):
        raise ValueError(f"unsafe native artifact path: {raw!r}")
    return relative


def _sha256_stream(stream: BinaryIO) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(1 << 20):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _resolve_link(parent: PurePosixPath, raw_target: str) -> PurePosixPath:
    if not raw_target or "\x00" in raw_target or "\\" in raw_target:
        raise ValueError(f"unsafe native artifact link: {raw_target!r}")
    target = PurePosixPath(raw_target)
    if target.is_absolute() or PureWindowsPath(raw_target).drive:
        raise ValueError(f"absolute native artifact link: {raw_target!r}")
    parts: list[str] = []
    for part in (*parent.parts, *target.parts):
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise ValueError(
                    f"native artifact link escapes its root: {raw_target!r}"
                )
            parts.pop()
        else:
            parts.append(part)
    return PurePosixPath(*parts)


def _verify_archive_directory_target(
    link_name: str,
    target: PurePosixPath,
    directory_members: set[str],
    symlink_members: dict[str, tuple[str, bool]],
) -> None:
    """Resolve directory links in an archive, including links in target paths."""
    visited: set[tuple[str, str]] = set()
    for _ in range(64):
        candidate = target.as_posix()
        for length in range(1, len(target.parts) + 1):
            prefix = PurePosixPath(*target.parts[:length])
            link = symlink_members.get(prefix.as_posix())
            if link is None:
                continue
            raw_target, is_directory = link
            if not is_directory:
                raise ValueError(
                    "download archive directory symlink traverses a file symlink: "
                    f"{link_name}"
                )
            state = (prefix.as_posix(), candidate)
            if state in visited:
                raise ValueError(
                    f"download archive directory symlink target cycles: {link_name}"
                )
            visited.add(state)
            resolved_prefix = _resolve_link(prefix.parent, raw_target)
            target = PurePosixPath(*resolved_prefix.parts, *target.parts[length:])
            if not (
                _inside("AI_Brain_Portable/apps", target)
                or _inside("AI_Brain_Portable/runtime/ghidra", target)
            ):
                raise ValueError(
                    "download archive directory symlink target escapes app/runtime: "
                    f"{link_name}"
                )
            break
        else:
            if candidate in directory_members:
                return
            raise ValueError(
                f"download archive directory symlink target is missing: {link_name}"
            )
    raise ValueError(
        f"download archive directory symlink target has too many links: {link_name}"
    )


def _resolve_archive_file_target(
    link_name: str,
    target: PurePosixPath,
    symlink_members: dict[str, tuple[str, bool]],
) -> PurePosixPath:
    """Resolve directory symlinks in a file link's parent path."""
    visited: set[tuple[str, str]] = set()
    for _ in range(64):
        candidate = target.as_posix()
        # Keep a final symlink as the inventory target; only resolve parent dirs.
        for length in range(1, len(target.parts)):
            prefix = PurePosixPath(*target.parts[:length])
            link = symlink_members.get(prefix.as_posix())
            if link is None:
                continue
            raw_target, is_directory = link
            if not is_directory:
                raise ValueError(
                    "download archive file symlink traverses a file symlink: "
                    f"{link_name}"
                )
            state = (prefix.as_posix(), candidate)
            if state in visited:
                raise ValueError(
                    f"download archive file symlink target cycles: {link_name}"
                )
            visited.add(state)
            resolved_prefix = _resolve_link(prefix.parent, raw_target)
            target = PurePosixPath(*resolved_prefix.parts, *target.parts[length:])
            break
        else:
            return target
    raise ValueError(
        f"download archive file symlink target has too many links: {link_name}"
    )


def _verify_native_manifest_entry(
    root: Path, entry: dict[str, object], *, label: str
) -> None:
    relative = _validate_member_name(entry.get("path", ""))
    path = root.joinpath(*relative.parts)
    entry_type = entry.get("entry_type")
    if entry_type == "directory_symlink":
        if not path.is_symlink() or os.readlink(path) != entry.get("symlink_target"):
            raise ValueError(f"{label} directory symlink changed: {relative}")
        try:
            payload = path.resolve(strict=True)
            payload.relative_to(root.resolve(strict=True))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"{label} directory symlink is broken or escaping: {relative}"
            ) from exc
        if not payload.is_dir():
            raise ValueError(
                f"{label} directory symlink target is not a directory: {relative}"
            )
        if "bytes" in entry or "sha256" in entry:
            raise ValueError(
                f"{label} directory symlink claims file hashes: {relative}"
            )
        return
    if entry_type is not None:
        raise ValueError(f"{label} has an unsupported entry type: {relative}")
    if path.is_symlink():
        if os.readlink(path) != entry.get("symlink_target"):
            raise ValueError(f"{label} symlink changed: {relative}")
        try:
            payload = path.resolve(strict=True)
            payload.relative_to(root.resolve(strict=True))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"{label} symlink is broken or escaping: {relative}"
            ) from exc
    else:
        if "symlink_target" in entry:
            raise ValueError(f"{label} symlink was replaced: {relative}")
        payload = path
    if not payload.is_file():
        raise ValueError(f"{label} file is missing: {relative}")
    if payload.stat().st_size != entry.get("bytes"):
        raise ValueError(f"{label} size changed: {relative}")
    if _sha256_path(payload) != entry.get("sha256"):
        raise ValueError(f"{label} SHA-256 changed: {relative}")


def _extract_native_tar(archive_path: Path, destination: Path) -> dict[str, object]:
    total_bytes = archive_path.stat().st_size
    if total_bytes > MAX_ARTIFACT_BYTES:
        raise ValueError(
            f"native artifact archive is unexpectedly large: {total_bytes:,} bytes"
        )
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        marker_members = [m for m in members if m.name == "metadata/native-target.json"]
        if len(marker_members) != 1 or not marker_members[0].isfile():
            raise ValueError(
                f"native artifact has no unique target receipt: {archive_path}"
            )
        marker_stream = archive.extractfile(marker_members[0])
        if marker_stream is None:
            raise ValueError("native target receipt could not be read")
        marker = json.loads(marker_stream.read().decode("utf-8"))
        target = marker.get("target")
        platform_label = marker.get("platform")
        if platform_label not in EXPECTED_PLATFORMS or not isinstance(target, str):
            raise ValueError("native target receipt is invalid")
        if not target.startswith(f"{platform_label}-"):
            raise ValueError(f"target {target!r} does not match {platform_label!r}")
        if platform_label == "windows" and target != "windows-x86_64":
            raise ValueError("the release requires a Windows x86_64 build")
        app_root = PurePosixPath("apps") / target / "AI_Brain"
        runtime_root = PurePosixPath("runtime") / "ghidra" / target
        allowed_metadata = {
            PurePosixPath("metadata/native-target.json"),
            PurePosixPath("metadata/partial_drive_manifest.json"),
        }
        seen: set[str] = set()
        symlinks: set[PurePosixPath] = set()
        directories: list[tuple[Path, int]] = []
        destination.mkdir(parents=True, exist_ok=False)

        for member in members:
            relative = _validate_member_name(member.name)
            if relative.as_posix() in seen:
                raise ValueError(f"duplicate native artifact path: {member.name}")
            seen.add(relative.as_posix())
            allowed = (
                _inside(app_root.as_posix(), relative)
                or _inside(runtime_root.as_posix(), relative)
                or relative in allowed_metadata
            )
            if not allowed:
                raise ValueError(f"unexpected file in native artifact: {member.name}")
            if member.islnk() or not (
                member.isdir() or member.isfile() or member.issym()
            ):
                raise ValueError(f"unsupported native artifact entry: {member.name}")
            target_path = destination.joinpath(*relative.parts)
            for ancestor in target_path.parents:
                if ancestor == destination.parent:
                    break
                if ancestor.is_symlink():
                    raise ValueError(
                        f"native archive path traverses a link: {member.name}"
                    )
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                directories.append((target_path, member.mode & 0o777))
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                link_path = _resolve_link(relative.parent, member.linkname)
                if not (
                    _inside(app_root.as_posix(), link_path)
                    or _inside(runtime_root.as_posix(), link_path)
                ):
                    raise ValueError(
                        f"native artifact link escapes its app/runtime: {member.name}"
                    )
                os.symlink(member.linkname, target_path)
                symlinks.add(relative)
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"native artifact file cannot be read: {member.name}")
            with source, target_path.open("xb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
            try:
                target_path.chmod(member.mode & 0o777)
            except OSError:
                pass

        for directory, mode in sorted(
            directories, key=lambda pair: len(pair[0].parts), reverse=True
        ):
            try:
                directory.chmod(mode)
            except OSError:
                pass

    metadata_path = destination / "metadata" / "partial_drive_manifest.json"
    if _sha256_path(metadata_path) != marker.get("partial_drive_manifest_sha256"):
        raise ValueError(f"partial drive receipt changed for {target}")
    manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
    if manifest.get("app_targets") != [target] or manifest.get("ghidra_targets") != [
        target
    ]:
        raise ValueError(f"partial manifest target mismatch for {target}")
    if manifest.get("shared_model", {}).get("model_id") != "Qwen/Qwen3-0.6B":
        raise ValueError(f"unexpected model identity in target receipt for {target}")

    for entry in manifest.get("files", []):
        category = entry.get("category")
        if category not in {"native_app", "ghidra_runtime"}:
            continue
        _verify_native_manifest_entry(
            destination, entry, label="native artifact"
        )

    source_root = Path(__file__).resolve().parents[2] / "ai-brain-build"
    sys.path.insert(0, str(source_root))
    from tools.assemble_external_drive import _verify_app, _verify_ghidra

    app_path = destination / app_root
    runtime_path = destination / runtime_root
    if _sha256_path(app_path / "PORTABLE_BUILD_MANIFEST.json") != marker.get(
        "app_manifest_sha256"
    ):
        raise ValueError(f"app manifest receipt changed for {target}")
    if _sha256_path(runtime_path / "GHIDRA_RUNTIME_MANIFEST.json") != marker.get(
        "ghidra_manifest_sha256"
    ):
        raise ValueError(f"Ghidra manifest receipt changed for {target}")
    _verify_app(app_path, target)
    _verify_ghidra(runtime_path, target)
    return {
        "platform": platform_label,
        "target": target,
        "app": str(app_path),
        "ghidra": str(runtime_path),
        "symlink_count": len(symlinks),
    }


def _verify_package_tar(
    archive_path: Path, deliverable_root: Path, manifest: dict[str, object]
) -> int:
    manifest_path = deliverable_root / "EXTERNAL_DRIVE_MANIFEST.json"
    manifest_bytes = manifest_path.read_bytes()
    exfat_layout = manifest.get("storage_layout") == "exfat-local-cache-v1"
    expected: dict[str, dict[str, object]] = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(
                "final external-drive manifest contains an invalid file entry"
            )
        relative = _validate_member_name(entry["path"]).as_posix()
        if exfat_layout and (
            "symlink_target" in entry or "entry_type" in entry
        ):
            raise ValueError(
                f"exFAT outer package cannot contain symlink entries: {relative}"
            )
        key = f"AI_Brain_Portable/{relative}"
        if key in expected:
            raise ValueError(f"duplicate final package manifest path: {relative}")
        expected[key] = entry
    manifest_key = "AI_Brain_Portable/EXTERNAL_DRIVE_MANIFEST.json"
    expected[manifest_key] = {
        "bytes": len(manifest_bytes),
        "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest": True,
    }
    if "AI_Brain_Portable/PORTABLE_BEGINNER_GUIDE.md" not in expected:
        raise ValueError("external-drive manifest omits the Korean beginner guide")

    seen: set[str] = set()
    directory_members: set[str] = set()
    directory_links: list[tuple[str, PurePosixPath]] = []
    file_links: list[tuple[str, PurePosixPath, dict[str, object]]] = []
    symlink_members: dict[str, tuple[str, bool]] = {}
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            relative = _validate_member_name(member.name)
            name = relative.as_posix()
            if (
                name != member.name
                or not relative.parts
                or relative.parts[0] != "AI_Brain_Portable"
            ):
                raise ValueError(
                    f"non-canonical path in download archive: {member.name}"
                )
            if member.isdir():
                directory_members.add(name)
                continue
            if exfat_layout and member.issym():
                raise ValueError(f"exFAT outer archive contains a symlink: {name}")
            if member.islnk() or not (member.isfile() or member.issym()):
                raise ValueError(f"unsupported entry in download archive: {name}")
            parts = relative.parts
            if len(parts) > 2 and parts[1] in {
                "state",
                "vault",
                "data",
                ".cache",
                ".git",
            }:
                raise ValueError(
                    f"clean package unexpectedly contains private files: {name}"
                )
            entry = expected.get(name)
            if entry is None:
                raise ValueError(f"unlisted file in download archive: {name}")
            if name in seen:
                raise ValueError(f"duplicate file in download archive: {name}")
            seen.add(name)
            link_target = entry.get("symlink_target")
            entry_type = entry.get("entry_type")
            if entry_type == "directory_symlink":
                if (
                    link_target is None
                    or not member.issym()
                    or member.linkname != link_target
                ):
                    raise ValueError(
                        f"download archive directory symlink changed: {name}"
                    )
                if "bytes" in entry or "sha256" in entry:
                    raise ValueError(
                        f"download archive directory symlink claims file hashes: {name}"
                    )
                resolved = _resolve_link(relative.parent, str(link_target))
                if not (
                    _inside("AI_Brain_Portable/apps", resolved)
                    or _inside("AI_Brain_Portable/runtime/ghidra", resolved)
                ):
                    raise ValueError(
                        "download archive directory symlink escapes app/runtime: "
                        f"{name}"
                    )
                directory_links.append((name, resolved))
                symlink_members[name] = (str(link_target), True)
                continue
            if entry_type is not None:
                raise ValueError(f"unsupported download archive entry type: {name}")
            if link_target is not None:
                if not member.issym() or member.linkname != link_target:
                    raise ValueError(f"download archive symlink changed: {name}")
                resolved = _resolve_link(relative.parent, str(link_target))
                file_links.append((name, resolved, entry))
                symlink_members[name] = (str(link_target), False)
                continue
            if not member.isfile() or member.size != entry.get("bytes"):
                raise ValueError(
                    f"download archive file size differs from manifest: {name}"
                )
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"download archive file cannot be read: {name}")
            with source:
                size, digest = _sha256_stream(source)
            if size != entry.get("bytes") or digest != entry.get("sha256"):
                raise ValueError(f"download archive SHA-256 mismatch: {name}")
    for link_name, target in directory_links:
        _verify_archive_directory_target(
            link_name, target, directory_members, symlink_members
        )
    for link_name, target, entry in file_links:
        resolved = _resolve_archive_file_target(
            link_name, target, symlink_members
        ).as_posix()
        target_entry = expected.get(resolved)
        if target_entry is None:
            raise ValueError(f"download archive symlink escapes inventory: {link_name}")
        if target_entry.get("bytes") != entry.get("bytes") or target_entry.get(
            "sha256"
        ) != entry.get("sha256"):
            raise ValueError(
                f"download archive symlink content receipt changed: {link_name}"
            )
    if seen != set(expected):
        missing = sorted(set(expected) - seen)
        raise ValueError(f"download archive is missing manifest files: {missing[:5]}")
    return len(expected) - 1


def assemble(
    *, artifact_root: Path, work_root: Path, source_root: Path, deliverable_root: Path
) -> dict[str, object]:
    source_root = source_root.resolve(strict=True)
    artifact_root = artifact_root.resolve(strict=True)
    work_root = work_root.resolve(strict=True)
    deliverable_root = deliverable_root.expanduser()
    if deliverable_root.exists() or deliverable_root.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite deliverable folder: {deliverable_root}"
        )
    work_root.mkdir(parents=True, exist_ok=True)
    native_root = work_root / "native-unpacked"
    if native_root.exists() or native_root.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite native staging folder: {native_root}"
        )
    native_root.mkdir()

    bundles = sorted(artifact_root.glob("ai-brain-native-*/native-artifacts.tar.gz"))
    if len(bundles) != 3:
        raise ValueError(f"expected 3 native artifacts, found {len(bundles)}")
    native: dict[str, dict[str, object]] = {}
    apps: dict[str, Path] = {}
    ghidra: dict[str, Path] = {}
    for bundle in bundles:
        slot = bundle.parent.name.removeprefix("ai-brain-native-")
        destination = native_root / slot
        receipt = _extract_native_tar(bundle, destination)
        bundle.unlink()
        if receipt["platform"] != slot:
            raise ValueError(
                f"artifact folder label disagrees with its receipt: {bundle}"
            )
        if slot in native:
            raise ValueError(f"duplicate native platform artifact: {slot}")
        target = str(receipt["target"])
        native[slot] = receipt
        apps[target] = Path(str(receipt["app"]))
        ghidra[target] = Path(str(receipt["ghidra"]))
    if set(native) != EXPECTED_PLATFORMS:
        raise ValueError(
            f"expected Windows, macOS and Linux, received {sorted(native)}"
        )
    targets = set(apps)
    if "windows-x86_64" not in targets:
        raise ValueError("Windows x86_64 native app/runtime is missing")
    if not any(target.startswith("macos-") for target in targets):
        raise ValueError("native macOS app/runtime is missing")
    if not any(target.startswith("linux-") for target in targets):
        raise ValueError("native Linux app/runtime is missing")

    clean_shared = work_root / "clean-shared-data"
    clean_shared.mkdir()
    for name in (
        "state",
        "models",
        "vault",
        "data",
        "brain_knowledge",
        "brain_snapshots",
        "skills",
        "specimens",
    ):
        (clean_shared / name).mkdir(parents=True, exist_ok=True)
    for name in ("config", "evaluation"):
        source = source_root / name
        if source.is_dir():
            shutil.copytree(source, clean_shared / name)
    (clean_shared / "research" / "alternative_datasets").mkdir(
        parents=True, exist_ok=True
    )

    command = [
        sys.executable,
        str(source_root / "tools" / "build_external_drive_package.py"),
        "--shared-data",
        str(clean_shared),
        "--work-parent",
        str(work_root),
        "--output",
        str(deliverable_root),
        "--exfat-compatible",
    ]
    for target in sorted(apps):
        command.extend(["--app", f"{target}={apps[target]}"])
        command.extend(["--ghidra", f"{target}={ghidra[target]}"])
    result = subprocess.run(command, cwd=source_root, check=False)
    if result.returncode:
        raise RuntimeError(
            "complete external-drive assembly failed with exit code "
            f"{result.returncode}"
        )

    manifest_path = deliverable_root / "EXTERNAL_DRIVE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("storage_layout") != "exfat-local-cache-v1":
        raise ValueError("final package is not using the exFAT-safe storage layout")
    expected_targets = sorted(apps)
    if (
        manifest.get("app_targets") != expected_targets
        or manifest.get("ghidra_targets") != expected_targets
    ):
        raise ValueError("final drive manifest does not contain all native targets")
    if not (deliverable_root / "PORTABLE_BEGINNER_GUIDE.md").is_file():
        raise ValueError(
            "final external-drive folder is missing the Korean beginner guide"
        )
    if any(manifest.get("shared_data", {}).get("skipped_entries", [])):
        raise ValueError("clean package unexpectedly skipped shared-data entries")

    # The verified external-drive tree now contains the copied artifacts; remove
    # the transfer copies before creating the downloadable archive to save runner disk.
    shutil.rmtree(native_root)
    shutil.rmtree(artifact_root)
    shutil.rmtree(clean_shared)

    archive_path = work_root / "AI_Brain_Portable_MULTI_OS_EXFAT.tar.gz"
    if archive_path.exists() or archive_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite package archive: {archive_path}")
    with tarfile.open(
        archive_path, mode="w:gz", compresslevel=1, format=tarfile.PAX_FORMAT
    ) as archive:
        archive.add(deliverable_root, arcname="AI_Brain_Portable", recursive=True)
    archived_file_count = _verify_package_tar(archive_path, deliverable_root, manifest)
    digest = _sha256_path(archive_path)
    sidecar_path = Path(str(archive_path) + ".sha256")
    sidecar_path.write_text(f"{digest}  {archive_path.name}\n", encoding="ascii")
    guide_copy = work_root / "PORTABLE_BEGINNER_GUIDE.md"
    shutil.copy2(deliverable_root / "PORTABLE_BEGINNER_GUIDE.md", guide_copy)
    native_summary = {
        slot: {
            "platform": receipt["platform"],
            "target": receipt["target"],
            "symlink_count": receipt["symlink_count"],
        }
        for slot, receipt in native.items()
    }
    report = {
        "package": "AI Brain exFAT-compatible multi-OS external-drive package",
        "archive": archive_path.name,
        "archive_bytes": archive_path.stat().st_size,
        "sha256": digest,
        "targets": expected_targets,
        "model_id": manifest.get("shared_model", {}).get("model_id"),
        "model_revision": manifest.get("shared_model", {}).get("source_revision"),
        "file_count": len(manifest.get("files", [])),
        "archive_file_count_verified": archived_file_count,
        "korean_beginner_guide_included": True,
        "personal_data_included": False,
        "storage_layout": manifest.get("storage_layout"),
        "exfat_compatible_outer_tree": True,
        "posix_payloads_extracted_to_host_cache": True,
        "external_drive_physical_tested": False,
        "native_runner_smokes": native_summary,
    }
    report_path = work_root / "AI_Brain_Portable_EXFAT_BUILD_REPORT.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.rmtree(deliverable_root)
    return {
        "archive": str(archive_path),
        "sidecar": str(sidecar_path),
        "report": str(report_path),
        "guide": str(guide_copy),
        "sha256": digest,
        "targets": expected_targets,
        "files": len(manifest.get("files", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--deliverable-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                assemble(
                    artifact_root=args.artifact_root,
                    work_root=args.work_root,
                    source_root=args.source_root,
                    deliverable_root=args.deliverable_root,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        tarfile.TarError,
        RuntimeError,
    ) as exc:
        parser.exit(2, f"[AI Brain final assembly] Refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
