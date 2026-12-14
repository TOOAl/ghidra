from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from tools import stage_brain_base_model as stager


def test_stage_model_uses_existing_ancestor_for_missing_output_parent(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "snapshot"
    source.mkdir()

    payloads = {
        "model.safetensors": b"small pinned model fixture",
        "config.json": json.dumps(
            {
                "model_type": stager.MODEL_TYPE,
                "architectures": [stager.MODEL_CLASS],
            }
        ).encode(),
        **{
            name: f"fixture:{name}".encode()
            for name in stager.MODEL_FILES
            if name != "config.json"
        },
    }
    for name, payload in payloads.items():
        (source / name).write_bytes(payload)
    license_payload = b"fixture license\n"
    (source / "LICENSE").write_bytes(license_payload)

    hashes = {
        name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()
    }
    hashes["LICENSE.txt"] = hashlib.sha256(license_payload).hexdigest()
    monkeypatch.setattr(stager, "MODEL_FILES_SHA256", hashes)
    monkeypatch.setattr(stager, "MODEL_SHA256", hashes["model.safetensors"])

    probed_paths: list[Path] = []

    def report_sufficient_space(path: str | Path) -> SimpleNamespace:
        probed_paths.append(Path(path))
        return SimpleNamespace(free=1 << 30)

    monkeypatch.setattr(stager.shutil, "disk_usage", report_sufficient_space)
    output = tmp_path / "created-after-preflight" / "nested" / "brain_model"

    staged = stager.stage_model(source, output)

    assert staged == output
    assert staged.is_dir()
    assert probed_paths == [tmp_path]
    manifest = json.loads((staged / "BRAIN_MODEL_MANIFEST.json").read_text())
    assert manifest["files"] == hashes
    assert (staged / "model.safetensors").read_bytes() == payloads["model.safetensors"]
