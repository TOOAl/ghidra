"""Streaming archive smoke tests; no full project data is staged."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import tarfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXPORTER_PATH = REPO / "stream_ai_brain_export.py"
_spec = importlib.util.spec_from_file_location("stream_ai_brain_export", EXPORTER_PATH)
assert _spec is not None and _spec.loader is not None
exporter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exporter)


def _decode_chunked(data: bytes) -> bytes:
    position = 0
    payload = bytearray()
    while True:
        end = data.index(b"\r\n", position)
        chunk_size = int(data[position:end], 16)
        position = end + 2
        if chunk_size == 0:
            assert data[position:] == b"\r\n"
            return bytes(payload)
        payload.extend(data[position : position + chunk_size])
        position += chunk_size
        assert data[position : position + 2] == b"\r\n"
        position += 2


def _sample_tree(tmp_path: Path) -> Path:
    root = tmp_path / "ai-brain"
    (root / ".hidden").mkdir(parents=True)
    (root / ".hidden" / "payload.txt").write_text("hidden data\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / "target.txt").write_text("symlink target\n", encoding="utf-8")
    try:
        (root / "alias.txt").symlink_to("target.txt")
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    return root


@pytest.mark.parametrize("compressed", [False, True], ids=["tar", "tar-gz"])
def test_authenticated_stream_payload_formats_preserve_full_tree(tmp_path, compressed):
    root = _sample_tree(tmp_path)
    manifest = exporter._inventory(root)
    wire = io.BytesIO()
    sink = exporter.ChunkedTarWriter(wire)

    exporter._write_archive_payload(sink, root, manifest, compressed=compressed)
    expected_digest = sink.finish()
    body = _decode_chunked(wire.getvalue())

    assert sink.bytes_written == len(body)
    assert hashlib.sha256(body).hexdigest() == expected_digest
    if compressed:
        assert body[:2] == b"\x1f\x8b"
        body = gzip.decompress(body)

    with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert "ai-brain/.hidden/payload.txt" in members
        assert "ai-brain/.git/HEAD" in members
        assert members["ai-brain/alias.txt"].issym()
        assert members["ai-brain/alias.txt"].linkname == "target.txt"
        sidecar = archive.extractfile("AI_Brain_export_manifest.json")
        assert sidecar is not None
        embedded = sidecar.read().decode("utf-8")

    assert '"symlink_count":1' in embedded
    assert '"root":"ai-brain"' in embedded


def test_tar_gz_http_route_authenticates_stream_and_reports_digest(tmp_path, monkeypatch):
    root = _sample_tree(tmp_path)
    manifest = exporter._inventory(root)
    monkeypatch.setattr(exporter, "BRAIN", root)
    server = exporter.ThreadingHTTPServer(("127.0.0.1", 0), exporter.ExportHandler)
    server.token = "x" * 48
    server.current_manifest = manifest
    server.last_export = None
    server.export_lock = threading.Lock()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        url = f"http://127.0.0.1:{server.server_port}/export.tar.gz"
        request = Request(url, headers={"Authorization": f"Bearer {server.token}"})
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
            assert response.headers.get_content_type() == "application/gzip"
            assert "AI_Brain_Arena.tar.gz" in response.headers["Content-Disposition"]
            body = response.read()

        with urlopen(
            Request(
                f"http://127.0.0.1:{server.server_port}/status",
                headers={"Authorization": f"Bearer {server.token}"},
            ),
            timeout=5,
        ) as response:
            status = json.loads(response.read().decode("utf-8"))

        assert status["completed"] is True
        assert status["consistent"] is True
        assert status["archive_format"] == "tar.gz"
        assert status["archive_bytes"] == len(body)
        assert status["sha256"] == hashlib.sha256(body).hexdigest()
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(body)), mode="r:") as archive:
            assert "ai-brain/.git/HEAD" in archive.getnames()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_tar_gz_http_route_rejects_missing_bearer_token(tmp_path, monkeypatch):
    root = _sample_tree(tmp_path)
    monkeypatch.setattr(exporter, "BRAIN", root)
    server = exporter.ThreadingHTTPServer(("127.0.0.1", 0), exporter.ExportHandler)
    server.token = "y" * 48
    server.current_manifest = exporter._inventory(root)
    server.last_export = None
    server.export_lock = threading.Lock()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"http://127.0.0.1:{server.server_port}/export.tar.gz", timeout=5)
        assert exc_info.value.code == 401
        assert server.last_export is None
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
