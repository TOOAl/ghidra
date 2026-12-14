from __future__ import annotations

import json
import shutil
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen


def test_source_ui_serves_page_and_status_with_isolated_state(tmp_path):
    from launch_brain import BrainState, make_handler

    source_root = Path(__file__).resolve().parents[1]
    root = tmp_path / "brain"
    for name in ("state", "models", "vault", "skills", "specimens", "runtime"):
        (root / name).mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_root / "web", root / "web")

    state = BrainState(root)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base_url + "/", timeout=20) as response:
            html = response.read().decode("utf-8")
            assert response.status == 200
            assert "window.__INITIAL_STATUS__" in html

        with urlopen(base_url + "/api/status", timeout=20) as response:
            status = json.load(response)
            assert response.status == 200
            assert status["ui_version"] == "7.0"
            assert {"cpu_runtime", "host", "soul"} <= status.keys()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
