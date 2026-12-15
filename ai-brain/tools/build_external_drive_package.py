#!/usr/bin/env python3
"""Build a private, ready-to-run external-drive package on a native host.

This is the local counterpart to the low-level app/runtime builders. It creates
an isolated build environment, verifies or downloads the pinned public Qwen3
checkpoint, builds the current host's frozen AI Brain app and Ghidra runtime,
then assembles them with the selected local state/vault/data on the destination
volume. No private source data is uploaded. Network access is used only for
pinned public dependencies, the pinned model, and the public Ghidra distribution.

A native app and Ghidra runtime can only be built on their matching OS/CPU. For
a multi-OS drive, pass previously native-built app/runtime directories with
repeated --app and --ghidra arguments. Without those inputs, use --allow-partial
only when a drive for the current host OS/architecture is intentional.

Example (run on the PC that has the external drive mounted):

  python tools/build_external_drive_package.py \
    --shared-data /path/to/private/ai-brain \
    --output /Volumes/AI_BRAIN/AI_Brain_Portable \
    --confirm-data-quiesced \
    --allow-partial

The output must be a new directory on a mounted, writable destination volume.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_engine.model_contract import (  # noqa: E402
    MODEL_FILES_SHA256,
    MODEL_ID,
    MODEL_REVISION,
)
from tools import assemble_external_drive as assembler  # noqa: E402
from tools import build_frozen_app as app_builder  # noqa: E402
from tools import package_ghidra_runtime as ghidra_builder  # noqa: E402
from tools.stage_brain_base_model import StageError, stage_model  # noqa: E402


class LocalPackageBuildError(RuntimeError):
    """A local private external-drive package could not be safely assembled."""


def _normalize_machine(machine: str) -> str:
    value = machine.strip().lower()
    return {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
    }.get(value, value)


def native_target() -> str:
    """Return the target tag for this OS/architecture or fail closed."""
    operating_system = {
        "Darwin": "macos",
        "Linux": "linux",
        "Windows": "windows",
    }.get(platform.system())
    architecture = _normalize_machine(platform.machine())
    target = f"{operating_system}-{architecture}" if operating_system else ""
    if target not in assembler.APP_TARGETS or target not in ghidra_builder.TARGETS:
        raise LocalPackageBuildError(
            "This native host is not a supported build target: "
            f"{platform.system()}/{platform.machine()}"
        )
    return target


def _parse_target_paths(values: Sequence[str], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    valid_targets = set(assembler.APP_TARGETS)
    for value in values:
        target, separator, raw_path = value.partition("=")
        if not separator or not target or not raw_path:
            raise LocalPackageBuildError(
                f"{option} expects TARGET=DIR, received {value!r}"
            )
        if target not in valid_targets:
            raise LocalPackageBuildError(
                f"{option} has unsupported target {target!r}; "
                f"choose one of {', '.join(sorted(valid_targets))}"
            )
        if target in result:
            raise LocalPackageBuildError(f"{option} repeats target {target!r}")
        path = Path(raw_path).expanduser()
        if path.is_symlink():
            raise LocalPackageBuildError(
                f"{option} input must not be a symlink: {path}"
            )
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise LocalPackageBuildError(
                f"{option} input does not exist: {path}"
            ) from exc
        if not resolved.is_dir():
            raise LocalPackageBuildError(
                f"{option} input is not a directory: {resolved}"
            )
        result[target] = resolved
    return result


def _normalize_artifact_paths(
    values: dict[str, Path], *, label: str, valid_targets: set[str]
) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for target, raw_path in values.items():
        if target not in valid_targets:
            raise LocalPackageBuildError(f"unsupported target in {label}: {target}")
        path = Path(raw_path).expanduser()
        if path.is_symlink():
            raise LocalPackageBuildError(f"{label} input must not be a symlink: {path}")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise LocalPackageBuildError(
                f"{label} input does not exist: {path}"
            ) from exc
        if not resolved.is_dir():
            raise LocalPackageBuildError(
                f"{label} input is not a directory: {resolved}"
            )
        result[target] = resolved
    return result


def _validate_target_coverage(
    app_targets: set[str],
    ghidra_targets: set[str],
    *,
    allow_partial: bool,
) -> None:
    if app_targets != ghidra_targets:
        missing_ghidra = sorted(app_targets - ghidra_targets)
        missing_apps = sorted(ghidra_targets - app_targets)
        details = []
        if missing_ghidra:
            details.append("Ghidra runtime missing for " + ", ".join(missing_ghidra))
        if missing_apps:
            details.append("native app missing for " + ", ".join(missing_apps))
        raise LocalPackageBuildError(
            "each target needs one app and runtime: " + "; ".join(details)
        )
    if not app_targets:
        raise LocalPackageBuildError(
            "at least one matching app/runtime target is required"
        )
    if allow_partial:
        return
    if "windows-x86_64" not in app_targets:
        raise LocalPackageBuildError(
            "complete drive needs a native Windows x86_64 app/runtime"
        )
    if not any(target.startswith("macos-") for target in app_targets):
        raise LocalPackageBuildError("complete drive needs a native macOS app/runtime")
    if not any(target.startswith("linux-") for target in app_targets):
        raise LocalPackageBuildError("complete drive needs a native Linux app/runtime")


def _normalize_output(path: Path, shared_data: Path) -> Path:
    requested = path.expanduser()
    if requested.name in {"", ".", ".."}:
        raise LocalPackageBuildError(
            "--output must name a new directory on the destination volume"
        )
    if requested.exists() or requested.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output: {requested}")
    try:
        parent = requested.parent.resolve(strict=True)
    except OSError as exc:
        raise LocalPackageBuildError(
            "destination volume is not mounted or its parent does not exist: "
            f"{requested.parent}"
        ) from exc
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        raise LocalPackageBuildError(
            f"destination parent is not a writable directory: {parent}"
        )
    output = parent / requested.name
    if output == shared_data or shared_data in output.parents:
        raise LocalPackageBuildError(
            "--output must not be inside the private shared-data source"
        )
    return output


def _private_data_present(shared_data: Path) -> bool:
    for name in ("state", "vault", "data", "brain_knowledge", "brain_snapshots"):
        candidate = shared_data / name
        if candidate.is_dir() and not candidate.is_symlink():
            try:
                next(candidate.iterdir())
            except StopIteration:
                continue
            return True
    return False


def _python_in_venv(venv: Path) -> Path:
    candidate = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not candidate.is_file():
        raise LocalPackageBuildError(
            f"isolated build Python was not created: {candidate}"
        )
    return candidate


def _run(
    command: Sequence[str | os.PathLike[str]],
    *,
    label: str,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"\n[AI Brain] {label}\n  {printable}", flush=True)
    try:
        result = subprocess.run(
            [str(part) for part in command],
            cwd=cwd,
            env=env,
            check=False,
        )
    except OSError as exc:
        raise LocalPackageBuildError(f"could not start {label}: {exc}") from exc
    if result.returncode != 0:
        raise LocalPackageBuildError(
            f"{label} failed with exit code {result.returncode}"
        )


def _create_build_environment(
    work_root: Path,
    *,
    need_app: bool,
    need_ghidra: bool,
    need_model_download: bool,
) -> Path:
    if sys.version_info < (3, 11):
        raise LocalPackageBuildError(
            "native release building requires CPython 3.11 or newer on the build host"
        )
    environment = work_root / "build-venv"
    _run(
        [sys.executable, "-m", "venv", environment],
        label="create isolated build environment",
    )
    python = _python_in_venv(environment)

    requirements = []
    if need_app:
        requirements.append(ROOT / "requirements-build.txt")
    if need_ghidra:
        requirements.append(ROOT / "requirements-ghidra-worker.txt")
    packages: list[str] = []
    if need_model_download and not need_app:
        packages.append("huggingface-hub==0.30.2")
    if requirements or packages:
        command: list[str | os.PathLike[str]] = [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
        ]
        for requirement in requirements:
            command.extend(["-r", requirement])
        command.extend(packages)
        _run(command, label="install pinned native build dependencies")
    return python


def _download_model_snapshot(python: Path, work_root: Path) -> Path:
    destination = work_root / "model-snapshot"
    cache = work_root / "hf-cache"
    destination.mkdir()
    cache.mkdir()
    allow_patterns = sorted(set(MODEL_FILES_SHA256) | {"LICENSE"})
    code = (
        "import json,sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], "
        "local_dir=sys.argv[3], cache_dir=sys.argv[4], "
        "allow_patterns=json.loads(sys.argv[5]), token=False, max_workers=4)"
    )
    _run(
        [
            python,
            "-c",
            code,
            MODEL_ID,
            MODEL_REVISION,
            destination,
            cache,
            json.dumps(allow_patterns),
        ],
        label=f"download pinned public model {MODEL_ID}@{MODEL_REVISION}",
    )
    return destination


def _prepare_model(
    *,
    explicit_source: Path | None,
    shared_data: Path,
    work_root: Path,
    build_python: Path | None,
    need_model_download: bool,
) -> Path:
    candidates: list[Path] = []
    if explicit_source is not None:
        candidates.append(explicit_source.expanduser())
    else:
        candidates.append(shared_data / "models" / "brain_model")

    for candidate in candidates:
        if candidate.is_symlink():
            raise LocalPackageBuildError(
                f"model input must not be a symlink: {candidate}"
            )
        if not candidate.exists():
            continue
        summary = app_builder._model_package_summary(candidate, verify_hashes=True)
        if summary["assets_complete"]:
            return candidate.resolve(strict=True)
        if explicit_source is not None:
            stage_output = work_root / "models" / "brain_model"
            stage_output.parent.mkdir(parents=True, exist_ok=True)
            print(
                "[AI Brain] The supplied model directory is a raw snapshot; "
                "staging it against the pinned SHA-256 contract.",
                flush=True,
            )
            try:
                return stage_model(candidate, stage_output)
            except (OSError, ValueError, StageError) as exc:
                raise LocalPackageBuildError(
                    f"cannot stage supplied model snapshot: {exc}"
                ) from exc

    if not need_model_download or build_python is None:
        raise LocalPackageBuildError(
            "no verified pinned model was found and no model download "
            "environment is available"
        )
    snapshot = _download_model_snapshot(build_python, work_root)
    stage_output = work_root / "models" / "brain_model"
    stage_output.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged = stage_model(snapshot, stage_output)
    except (OSError, ValueError, StageError) as exc:
        raise LocalPackageBuildError(
            f"downloaded model failed pinned staging: {exc}"
        ) from exc
    for temporary_model_path in (snapshot, work_root / "hf-cache"):
        if temporary_model_path.exists() and not temporary_model_path.is_symlink():
            shutil.rmtree(temporary_model_path)
    return staged


def _fetch_ghidra_distribution(work_root: Path, env: dict[str, str]) -> Path:
    cache = work_root / "toolchain"
    cache.mkdir()
    env = env.copy()
    env["BRAIN_TOOLCHAIN_DIR"] = str(cache)
    interpreter_dir = str(Path(sys.executable).resolve().parent)
    env["PATH"] = interpreter_dir + os.pathsep + env.get("PATH", "")
    if os.name == "nt":
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if not shell:
            raise LocalPackageBuildError(
                "PowerShell is required to fetch the native Windows Ghidra distribution"
            )
        command = [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            ROOT / "tools" / "fetch_ghidra_dist.ps1",
        ]
    else:
        shell = shutil.which("bash")
        if not shell:
            raise LocalPackageBuildError(
                "Bash is required to fetch the native Ghidra distribution"
            )
        command = [shell, ROOT / "tools" / "fetch_ghidra_dist.sh"]
    _run(
        command,
        label="fetch and checksum-verify the public Ghidra distribution",
        env=env,
    )
    candidates = sorted(
        path
        for path in (cache / "ghidra_dist").iterdir()
        if path.is_dir() and not path.is_symlink() and path.name.startswith("ghidra_")
    )
    if len(candidates) != 1:
        raise LocalPackageBuildError(
            "Ghidra fetch did not produce exactly one ghidra_* distribution directory"
        )
    return candidates[0]


def build_external_drive_package(
    *,
    output: Path,
    shared_data: Path,
    model_source: Path | None = None,
    ghidra_distribution: Path | None = None,
    apps: dict[str, Path] | None = None,
    ghidra: dict[str, Path] | None = None,
    allow_partial: bool = False,
    confirm_data_quiesced: bool = False,
    work_parent: Path | None = None,
    keep_work: bool = False,
    exfat_compatible: bool = False,
) -> Path:
    """Build missing native artifacts and assemble a new private drive tree."""
    source_requested = shared_data.expanduser()
    if source_requested.is_symlink():
        raise LocalPackageBuildError("--shared-data must not be a symlink")
    try:
        source_root = source_requested.resolve(strict=True)
    except OSError as exc:
        raise LocalPackageBuildError(
            f"shared-data source is missing: {source_requested}"
        ) from exc
    if not source_root.is_dir():
        raise LocalPackageBuildError(
            f"shared-data source is not a directory: {source_root}"
        )
    models_dir = source_root / "models"
    model_dir = models_dir / "brain_model"
    if models_dir.is_symlink() or (models_dir.exists() and not models_dir.is_dir()):
        raise LocalPackageBuildError("shared-data models/ must be a real directory")
    if model_dir.is_symlink() or (model_dir.exists() and not model_dir.is_dir()):
        raise LocalPackageBuildError(
            "shared-data models/brain_model must be a real directory"
        )
    if _private_data_present(source_root) and not confirm_data_quiesced:
        raise LocalPackageBuildError(
            "private state/vault/data are present. Stop all AI Brain, training, "
            "and database writers, then rerun with --confirm-data-quiesced so "
            "the copied state is a consistent snapshot."
        )

    output_path = _normalize_output(output, source_root)
    current = native_target()
    app_paths = _normalize_artifact_paths(
        dict(apps or {}), label="--app", valid_targets=set(assembler.APP_TARGETS)
    )
    ghidra_paths = _normalize_artifact_paths(
        dict(ghidra or {}), label="--ghidra", valid_targets=set(ghidra_builder.TARGETS)
    )

    # The current host can build exactly one OS/architecture. Other target pairs
    # must already exist as outputs of native builds on those platforms.
    planned_apps = set(app_paths) | {current}
    planned_ghidra = set(ghidra_paths) | {current}
    _validate_target_coverage(planned_apps, planned_ghidra, allow_partial=allow_partial)

    build_app = current not in app_paths
    build_ghidra = current not in ghidra_paths
    needs_ghidra_fetch = build_ghidra and ghidra_distribution is None

    if model_source is not None:
        requested_model_source = model_source.expanduser()
        if requested_model_source.is_symlink():
            raise LocalPackageBuildError("--model-source must not be a symlink")
        try:
            source_model_path = requested_model_source.resolve(strict=True)
        except OSError as exc:
            raise LocalPackageBuildError(
                f"--model-source does not exist: {requested_model_source}"
            ) from exc
    else:
        source_model_path = source_root / "models" / "brain_model"
        if source_model_path.is_symlink():
            raise LocalPackageBuildError(
                "shared-data models/brain_model must not be a symlink"
            )
    if ghidra_distribution is not None:
        requested_distribution = ghidra_distribution.expanduser()
        if requested_distribution.is_symlink():
            raise LocalPackageBuildError("--ghidra-distribution must not be a symlink")
        try:
            ghidra_distribution = requested_distribution.resolve(strict=True)
        except OSError as exc:
            raise LocalPackageBuildError(
                f"--ghidra-distribution does not exist: {requested_distribution}"
            ) from exc
    model_available = False
    if not source_model_path.is_symlink() and source_model_path.exists():
        model_available = app_builder._model_package_summary(
            source_model_path, verify_hashes=True
        )["assets_complete"]
    needs_model_download = not model_available and model_source is None
    needs_build_environment = build_app or build_ghidra or needs_model_download

    scratch_parent = (
        work_parent.expanduser()
        if work_parent is not None
        else Path(tempfile.gettempdir())
    )
    try:
        scratch_parent = scratch_parent.resolve(strict=True)
    except OSError as exc:
        raise LocalPackageBuildError(
            f"scratch directory does not exist: {scratch_parent}"
        ) from exc
    if not scratch_parent.is_dir() or not os.access(scratch_parent, os.W_OK):
        raise LocalPackageBuildError(
            f"scratch location is not a writable directory: {scratch_parent}"
        )

    work_root = Path(
        tempfile.mkdtemp(prefix="ai-brain-portable-build-", dir=scratch_parent)
    )
    completed = False
    try:
        build_python: Path | None = None
        if needs_build_environment:
            build_python = _create_build_environment(
                work_root,
                need_app=build_app,
                need_ghidra=build_ghidra,
                need_model_download=needs_model_download,
            )
        model_root = _prepare_model(
            explicit_source=model_source,
            shared_data=source_root,
            work_root=work_root,
            build_python=build_python,
            need_model_download=needs_model_download,
        )

        if build_app:
            if build_python is None:
                raise LocalPackageBuildError(
                    "internal error: missing native app build environment"
                )
            app_path = work_root / "apps" / current / "AI_Brain"
            app_path.parent.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    build_python,
                    ROOT / "tools" / "build_frozen_app.py",
                    "--output",
                    app_path,
                    "--model-source",
                    model_root,
                ],
                label=f"build and model-smoke-test native AI Brain app for {current}",
            )
            app_paths[current] = app_path

        if build_ghidra:
            if build_python is None:
                raise LocalPackageBuildError(
                    "internal error: missing Ghidra worker build environment"
                )
            distribution = ghidra_distribution
            if distribution is None:
                if not needs_ghidra_fetch:
                    raise LocalPackageBuildError(
                        "no native Ghidra distribution is available"
                    )
                distribution = _fetch_ghidra_distribution(work_root, os.environ)
            runtime_path = work_root / "ghidra" / current
            runtime_path.parent.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    build_python,
                    ROOT / "tools" / "package_ghidra_runtime.py",
                    "--distribution",
                    distribution,
                    "--output",
                    runtime_path,
                    "--target",
                    current,
                ],
                label=(
                    f"package and analyze-smoke-test native Ghidra runtime for "
                    f"{current}"
                ),
            )
            ghidra_paths[current] = runtime_path

        result = assembler.assemble_external_drive(
            apps=app_paths,
            ghidra=ghidra_paths,
            shared_data=source_root,
            model_source=model_root,
            output=output_path,
            allow_partial=allow_partial,
            exfat_compatible=exfat_compatible,
        )
        verification = assembler.verify_external_drive(result, verify_shared_data=True)
        if verification.get("ok") is not True:
            raise LocalPackageBuildError(
                "assembled external-drive verification did not pass"
            )
        print(
            "[AI Brain] Package verified. Private source data was copied only to "
            "the selected local drive; nothing was uploaded.",
            flush=True,
        )
        completed = True
        return result
    except BaseException:
        if not keep_work:
            print(
                f"[AI Brain] Build workspace retained for diagnosis: {work_root}",
                file=sys.stderr,
            )
        raise
    finally:
        if completed and not keep_work:
            try:
                shutil.rmtree(work_root)
            except OSError as exc:
                print(
                    "[AI Brain] Could not remove temporary build workspace "
                    f"{work_root}: {exc}",
                    file=sys.stderr,
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new folder on the mounted external drive",
    )
    parser.add_argument(
        "--shared-data",
        type=Path,
        default=ROOT,
        help="local private data source; defaults to this ai-brain tree",
    )
    parser.add_argument(
        "--model-source",
        type=Path,
        help=(
            "verified model directory or raw local Hugging Face snapshot; "
            "otherwise download the pinned public model"
        ),
    )
    parser.add_argument(
        "--ghidra-distribution",
        type=Path,
        help=(
            "native Ghidra ZIP/TAR or extracted directory; fetched and "
            "checksum-verified automatically if absent"
        ),
    )
    parser.add_argument(
        "--app",
        action="append",
        default=[],
        metavar="TARGET=DIR",
        help="reuse a smoke-tested app from another OS target; repeat per target",
    )
    parser.add_argument(
        "--ghidra",
        action="append",
        default=[],
        metavar="TARGET=DIR",
        help=(
            "reuse a smoke-tested Ghidra runtime from another target; repeat per target"
        ),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "permit a package limited to supplied/native OS targets; "
            "missing platforms will not run"
        ),
    )
    parser.add_argument(
        "--exfat-compatible",
        action="store_true",
        help=(
            "store POSIX native bundles in archives and extract them to a local "
            "cache at launch so the external drive can use exFAT"
        ),
    )
    parser.add_argument(
        "--confirm-data-quiesced",
        action="store_true",
        help="confirm writers are stopped before private state/vault/data are copied",
    )
    parser.add_argument(
        "--work-parent",
        type=Path,
        help="writable scratch volume for model and temporary native build outputs",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="keep the private temporary build workspace after successful assembly",
    )
    args = parser.parse_args(argv)
    try:
        apps = _parse_target_paths(args.app, "--app")
        ghidra = _parse_target_paths(args.ghidra, "--ghidra")
        result = build_external_drive_package(
            output=args.output,
            shared_data=args.shared_data,
            model_source=args.model_source,
            ghidra_distribution=args.ghidra_distribution,
            apps=apps,
            ghidra=ghidra,
            allow_partial=args.allow_partial,
            confirm_data_quiesced=args.confirm_data_quiesced,
            work_parent=args.work_parent,
            keep_work=args.keep_work,
            exfat_compatible=args.exfat_compatible,
        )
    except (
        LocalPackageBuildError,
        assembler.DriveAssemblyError,
        app_builder.BundleBuildError,
        ghidra_builder.GhidraPackageError,
        StageError,
        FileExistsError,
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"[AI Brain] Private drive package build failed: {exc}", file=sys.stderr)
        return 2
    manifest_path = result / "EXTERNAL_DRIVE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    targets = ", ".join(manifest.get("app_targets", []))
    print(f"[AI Brain] New package: {result}")
    print(f"[AI Brain] App and Ghidra runtime targets: {targets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
