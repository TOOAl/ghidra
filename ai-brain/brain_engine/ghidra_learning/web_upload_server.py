#!/usr/bin/env python3
"""
Phase 14: Web Upload Server - GUI File Upload Interface.

Provides a web-based drag-and-drop file upload interface for the brain.
Users can drop binaries, source code, or knowledge files directly from
their browser, and the brain will analyze them automatically.

Built on Python standard library http.server - no external dependencies.

Design principles:
  - Drag-and-drop: modern HTML5 file drop zone
  - Real-time progress: Server-Sent Events or polling for job status
  - Batch support: multiple files uploaded at once
  - Pure Python standard library
  - Embeddable: can run alongside launch_brain.py or standalone
"""

from __future__ import annotations

import cgi
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..self_learning.external_feedback_loop import (
    ExternalFeedbackLoop,
)
from .batch_analyzer import (
    BatchAnalyzer,
    create_batch_analyzer,
)
from .file_watcher import (
    FileWatcher,
    create_file_watcher,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_HOST: str = "0.0.0.0"
DEFAULT_PORT: int = 8766
DEFAULT_UPLOAD_DIR: str = "uploads"
MAX_CONTENT_LENGTH: int = 500 * 1024 * 1024  # 500 MB


# ---------------------------------------------------------------------------
# HTML Frontend (inline, drag-and-drop)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Brain - External Drive Interface</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Courier New', monospace;
            background: #0a0a0a;
            color: #00ff41;
            height: 100vh;
            overflow: hidden;
        }
        .header {
            background: #111;
            border-bottom: 2px solid #00ff41;
            padding: 15px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .brain-status {
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .status-indicator {
            width: 12px;
            height: 12px;
            background: #00ff41;
            border-radius: 50%;
            box-shadow: 0 0 10px #00ff41;
            animation: pulse 2s infinite;
        }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        .main {
            display: flex;
            height: calc(100vh - 50px);
        }
        .panel {
            border: 1px solid #333;
            padding: 15px;
            overflow-y: auto;
        }
        .left { flex: 1; border-right: 1px solid #333; }
        .right { width: 320px; border-left: 1px solid #333; }
        .drop-zone {
            border: 3px dashed #00ff41;
            border-radius: 8px;
            padding: 40px;
            text-align: center;
            margin-bottom: 20px;
            transition: all 0.3s;
        }
        .drop-zone.dragover {
            background: #003300;
            border-color: #00ff00;
        }
        .drop-zone p { margin-bottom: 10px; }
        .file-input { margin-bottom: 10px; }
        .btn {
            background: #003300;
            color: #00ff41;
            border: 1px solid #00ff41;
            padding: 10px 20px;
            cursor: pointer;
            font-family: inherit;
        }
        .btn:hover { background: #00ff41; color: #000; }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .chat-window {
            height: 300px;
            overflow-y: auto;
            background: #050505;
            border: 1px solid #333;
            padding: 10px;
            margin-bottom: 10px;
            border-radius: 4px;
        }
        .msg { margin-bottom: 10px; padding: 8px; border-radius: 4px; }
        .msg.user { background: #002200; border-left: 3px solid #00ff41; }
        .msg.brain { background: #000022; border-left: 3px solid #0044ff; color: #44aaff; }
        .msg.system { background: #220000; border-left: 3px solid #ff4444; color: #ffaaaa; font-size: 0.9em; }
        .input-group { display: flex; gap: 8px; }
        .input-group input { flex: 1; background: #050505; border: 1px solid #333; color: #00ff41; padding: 8px; }
        .status-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 15px; }
        .stat-card { background: #050505; border: 1px solid #333; padding: 10px; border-radius: 4px; }
        .stat-label { font-size: 0.8em; color: #888; margin-bottom: 4px; }
        .stat-value { font-size: 1.1em; font-weight: bold; }
        .file-list { max-height: 200px; overflow-y: auto; }
        .file-item { padding: 8px; border-bottom: 1px solid #333; font-size: 0.9em; }
        .file-item:last-child { border-bottom: none; }
        .progress { height: 6px; background: #050505; border: 1px solid #333; margin-top: 8px; border-radius: 3px; overflow: hidden; }
        .progress-bar { height: 100%; background: #00ff41; width: 0%; transition: width 0.3s; }
        .hidden { display: none; }
        h2 { margin-bottom: 15px; color: #00ff41; font-size: 1.1em; }
        .small { font-size: 0.8em; color: #888; }
    </style>
</head>
<body>
    <div class="header">
        <div class="brain-status">
            <div class="status-indicator"></div>
            <span><strong>AI BRAIN v1.2.4</strong></span>
            <span>External Drive Mode</span>
            <span id="drive-status">● Drive Connected</span>
        </div>
        <div>
            <button class="btn" onclick="refreshStats()">Refresh</button>
        </div>
    </div>

    <div class="main">
        <div class="panel left">
            <h2>💬 Brain Chat</h2>
            <div class="chat-window" id="chatWindow">
                <div class="msg system">Brain initialized. Ready for file upload.</div>
            </div>
            <div class="input-group">
                <input type="text" id="chatInput" placeholder="Type your command..." onkeypress="if(event.key==='Enter')sendChat()">
                <button class="btn" onclick="sendChat()">Send</button>
            </div>
            <h2>📁 File Upload (Drag & Drop)</h2>
            <div class="drop-zone" id="dropZone">
                <p>📂 파일을 여기로 드래그하세요</p>
                <p class="small">PE/ELF 바이너리, Python 소스 코드, 지식 데이터 지원</p>
                <input type="file" id="fileInput" multiple class="file-input">
                <br>
                <button class="btn" onclick="document.getElementById('fileInput').click()">파일 선택</button>
                <button class="btn" onclick="startBatchAnalysis()">분석 시작</button>
            </div>
            <div class="progress" id="uploadProgress" style="display:none;">
                <div class="progress-bar" id="uploadProgressBar"></div>
            </div>
            <div class="file-list" id="fileList"></div>
        </div>

        <div class="panel right">
            <h2>📊 Work Status</h2>
            <div class="status-grid">
                <div class="stat-card">
                    <div class="stat-label">Confidence</div>
                    <div class="stat-value" id="statConfidence">--</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Latency</div>
                    <div class="stat-value" id="statLatency">--</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Error Rate</div>
                    <div class="stat-value" id="statError">--</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Batch Jobs</div>
                    <div class="stat-value" id="statJobs">0</div>
                </div>
            </div>
            <h2>🔄 Active Jobs</h2>
            <div id="jobsList" class="file-list"></div>
            <h2>📋 System Log</h2>
            <div class="chat-window" id="systemLog" style="height:200px;"></div>
        </div>
    </div>

    <script>
        let selectedFiles = [];
        let jobCounter = 0;

        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const fileList = document.getElementById('fileList');

        // Drag & Drop handlers
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            handleFiles(e.dataTransfer.files);
        });

        fileInput.addEventListener('change', (e) => {
            handleFiles(e.target.files);
        });

        function handleFiles(files) {
            for (let f of files) {
                selectedFiles.push(f);
                addFileToList(f);
            }
            updateFileList();
        }

        function addFileToList(file) {
            const div = document.createElement('div');
            div.className = 'file-item';
            div.id = 'file_' + file.name.replace(/[^a-z0-9]/gi, '_');
            div.innerHTML = `<strong>📄 ${file.name}</strong> <span class="small">(${formatSize(file.size)})</span>`;
            fileList.appendChild(div);
        }

        function updateFileList() {
            // Already handled in addFileToList
        }

        function formatSize(bytes) {
            if (bytes === 0) return '0 Bytes';
            const k = 1024;
            const sizes = ['Bytes', 'KB', 'MB', 'GB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
        }

        function clearSelected() {
            selectedFiles = [];
            fileList.innerHTML = '';
        }

        async function startBatchAnalysis() {
            if (selectedFiles.length === 0) {
                addSystemMsg('No files selected');
                return;
            }

            const formData = new FormData();
            for (let f of selectedFiles) {
                formData.append('files', f);
            }

            const btn = event.target;
            btn.disabled = true;
            btn.textContent = 'Uploading...';

            try {
                const resp = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await resp.json();

                if (data.success) {
                    addSystemMsg(`Batch job created: ${data.job_id} (${data.file_count} files)`);
                    addChatMsg('system', `Batch job ${data.job_id} created with ${data.file_count} files`);
                    clearSelected();
                    fileList.innerHTML = '';
                    btn.disabled = false;
                    btn.textContent = '분석 시작';
                    pollJobStatus(data.job_id);
                } else {
                    addSystemMsg('Upload failed: ' + (data.error || 'unknown'));
                    btn.disabled = false;
                    btn.textContent = '분석 시작';
                }
            } catch (e) {
                addSystemMsg('Error: ' + e.message);
                btn.disabled = false;
                btn.textContent = '분석 시작';
            }
        }

        async function pollJobStatus(jobId) {
            const interval = setInterval(async () => {
                try {
                    const resp = await fetch(`/job/${jobId}`);
                    const job = await resp.json();

                    const jobsList = document.getElementById('jobsList');
                    let jobHtml = `<div class="file-item"><strong>${job.job_id}</strong> - ${job.status} (${job.progress_percent}%)</div>`;
                    jobsList.innerHTML = jobHtml;

                    if (job.status === 'completed' || job.status === 'cancelled') {
                        clearInterval(interval);
                        addSystemMsg(`Job ${jobId} finished: ${job.status}`);
                    }
                } catch (e) {
                    clearInterval(interval);
                }
            }, 2000);
        }

        async function refreshStats() {
            try {
                const resp = await fetch('/stats');
                const stats = await resp.json();
                document.getElementById('statConfidence').textContent = stats.avg_confidence;
                document.getElementById('statLatency').textContent = stats.avg_latency_ms + 'ms';
                document.getElementById('statError').textContent = (stats.total_files_failed / Math.max(stats.total_files, 1) * 100).toFixed(1) + '%';
                document.getElementById('statJobs').textContent = stats.total_jobs;
            } catch (e) {
                addSystemMsg('Stats error: ' + e.message);
            }
        }

        function addChatMsg(type, text) {
            const window = document.getElementById('chatWindow');
            const div = document.createElement('div');
            div.className = 'msg ' + type;
            div.textContent = text;
            window.appendChild(div);
            window.scrollTop = window.scrollHeight;
        }

        function addSystemMsg(text) {
            addChatMsg('system', text);
        }

        async function sendChat() {
            const input = document.getElementById('chatInput');
            const text = input.value.trim();
            if (!text) return;

            addChatMsg('user', text);
            input.value = '';

            try {
                const resp = await fetch('/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({message: text})
                });
                const data = await resp.json();
                addChatMsg('brain', data.response || 'No response');
            } catch (e) {
                addChatMsg('system', 'Chat error: ' + e.message);
            }
        }

        // Initialize
        refreshStats();
        setInterval(refreshStats, 5000);
    </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------


class UploadHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the web upload server."""

    # These are set by the server factory
    batch_analyzer: BatchAnalyzer | None = None
    file_watcher: FileWatcher | None = None
    external_feedback_loop: ExternalFeedbackLoop | None = None
    upload_dir: Path | None = None
    log_messages: list[str] = []

    def log_message(self, format, *args):
        msg = f"{self.address_string()} - {format % args}"
        self.log_messages.append(msg)
        if len(self.log_messages) > 100:
            self.log_messages = self.log_messages[-100:]
        super().log_message(format, *args)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            self._send_html(HTML_TEMPLATE)
        elif self.path == "/stats":
            self._handle_stats()
        elif self.path.startswith("/job/"):
            job_id = self.path.split("/job/", 1)[1]
            self._handle_job_status(job_id)
        elif self.path == "/jobs":
            self._handle_jobs()
        elif self.path == "/watcher":
            self._handle_watcher_status()
        elif self.path == "/logs":
            self._handle_logs()
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path == "/upload":
            self._handle_upload()
        elif self.path == "/chat":
            self._handle_chat()
        elif self.path == "/batch":
            self._handle_batch()
        elif self.path == "/feedback/rating":
            self._handle_feedback_rating()
        elif self.path == "/feedback/correction":
            self._handle_feedback_correction()
        elif self.path == "/watcher/start":
            self._handle_watcher_start()
        elif self.path == "/watcher/stop":
            self._handle_watcher_stop()
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def _handle_upload(self) -> None:
        """Handle file upload (multipart/form-data)."""
        try:
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                self._send_json({"error": "expected multipart/form-data"}, HTTPStatus.BAD_REQUEST)
                return

            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={"REQUEST_METHOD": "POST"},
            )

            uploaded_files = []
            upload_dir = self.upload_dir or Path("uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)

            for item in form.list:
                if item.filename and item.file:
                    filename = os.path.basename(item.filename)
                    dest = upload_dir / filename
                    with open(dest, "wb") as f:
                        while True:
                            chunk = item.file.read(8192)
                            if not chunk:
                                break
                            f.write(chunk)
                    uploaded_files.append(str(dest))

            if not uploaded_files:
                self._send_json({"error": "no files uploaded"}, HTTPStatus.BAD_REQUEST)
                return

            # Create batch job
            analyzer = self.batch_analyzer
            if analyzer is None:
                self._send_json({"error": "analyzer not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            job_id = analyzer.create_job(uploaded_files)

            self._send_json({
                "success": True,
                "job_id": job_id,
                "file_count": len(uploaded_files),
                "files": uploaded_files,
            })

        except Exception as e:
            self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_chat(self) -> None:
        """Handle chat message from frontend."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)
            message = data.get("message", "")
            rating = data.get("rating")  # Optional: 1.0 ~ 5.0 user rating

            # Simple echo response with brain-style prefix
            response = f"Brain received: {message}\n(I'm running on external drive. Use /upload to analyze files.)"

            # If a rating is provided, record it as external feedback
            fb_loop = self.external_feedback_loop
            if fb_loop is not None and rating is not None:
                try:
                    fb_loop.add_user_rating(
                        rating=float(rating),
                        content=message,
                        context={"source": "web_chat"},
                    )
                except Exception:
                    pass  # Feedback collection failure should not break chat

            self._send_json({"response": response})

        except Exception as e:
            self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_feedback_rating(self) -> None:
        """Handle user rating feedback (1.0 ~ 5.0)."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)
            rating = data.get("rating")
            message = data.get("message", "")

            if rating is None:
                self._send_json(
                    {"error": "rating is required"}, HTTPStatus.BAD_REQUEST
                )
                return

            fb_loop = self.external_feedback_loop
            if fb_loop is None:
                self._send_json(
                    {"error": "feedback loop not initialized"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return

            entry_id = fb_loop.add_user_rating(
                rating=float(rating),
                content=message,
                context={"source": "web_feedback_api"},
            )

            self._send_json(
                {
                    "success": True,
                    "entry_id": entry_id,
                    "message": "User rating recorded",
                }
            )

        except Exception as e:
            self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_feedback_correction(self) -> None:
        """Handle user correction feedback."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)
            original = data.get("original", "")
            corrected = data.get("corrected", "")

            if not original or not corrected:
                self._send_json(
                    {"error": "original and corrected are required"},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            fb_loop = self.external_feedback_loop
            if fb_loop is None:
                self._send_json(
                    {"error": "feedback loop not initialized"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return

            entry_id = fb_loop.add_user_correction(
                original_content=original,
                corrected_content=corrected,
                context={"source": "web_feedback_api"},
            )

            self._send_json(
                {
                    "success": True,
                    "entry_id": entry_id,
                    "message": "User correction recorded",
                }
            )

        except Exception as e:
            self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_batch(self) -> None:
        """Create a batch job from file paths."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)
            file_paths = data.get("files", [])
            analysis_types = data.get("analysis_types")

            if not file_paths:
                self._send_json({"error": "no files specified"}, HTTPStatus.BAD_REQUEST)
                return

            analyzer = self.batch_analyzer
            if analyzer is None:
                self._send_json({"error": "analyzer not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            job_id = analyzer.create_job(file_paths, analysis_types)

            self._send_json({
                "success": True,
                "job_id": job_id,
                "file_count": len(file_paths),
            })

        except Exception as e:
            self._send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_stats(self) -> None:
        """Return batch statistics."""
        analyzer = self.batch_analyzer
        if analyzer is None:
            self._send_json({"error": "analyzer not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        stats = analyzer.get_stats()
        self._send_json(stats.to_dict())

    def _handle_job_status(self, job_id: str) -> None:
        """Return status of a specific job."""
        analyzer = self.batch_analyzer
        if analyzer is None:
            self._send_json({"error": "analyzer not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        job = analyzer.get_job(job_id)
        if job is None:
            self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_json(job.to_dict())

    def _handle_jobs(self) -> None:
        """Return all jobs."""
        analyzer = self.batch_analyzer
        if analyzer is None:
            self._send_json({"error": "analyzer not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        jobs = analyzer.get_all_jobs()
        self._send_json({"jobs": [j.to_dict() for j in jobs]})

    def _handle_watcher_status(self) -> None:
        """Return file watcher status."""
        watcher = self.file_watcher
        if watcher is None:
            self._send_json({"error": "watcher not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json(watcher.get_stats().to_dict())

    def _handle_watcher_start(self) -> None:
        """Start the file watcher."""
        watcher = self.file_watcher
        if watcher is None:
            self._send_json({"error": "watcher not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        watcher.start()
        self._send_json({"success": True, "message": "watcher started"})

    def _handle_watcher_stop(self) -> None:
        """Stop the file watcher."""
        watcher = self.file_watcher
        if watcher is None:
            self._send_json({"error": "watcher not initialized"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        watcher.stop()
        self._send_json({"success": True, "message": "watcher stopped"})

    def _handle_logs(self) -> None:
        """Return recent server logs."""
        self._send_json({"logs": self.log_messages[-50:]})


# ---------------------------------------------------------------------------
# Web Upload Server
# ---------------------------------------------------------------------------


class WebUploadServer:
    """Web server for drag-and-drop file upload and batch analysis control."""

    def __init__(
        self,
        state_dir: Path | str,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        upload_dir: Path | str | None = None,
        watch_dir: Path | str | None = None,
        external_feedback_loop: ExternalFeedbackLoop | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.port = port
        self.upload_dir = Path(upload_dir or self.state_dir / DEFAULT_UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        # Components
        self.batch_analyzer = create_batch_analyzer(
            state_dir=self.state_dir,
        )
        self.file_watcher = create_file_watcher(
            watch_dir=watch_dir or self.state_dir / "watch",
            auto_analyze=False,
        )
        self.external_feedback_loop = external_feedback_loop

        # Server
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Attach components to handler class
        UploadHandler.batch_analyzer = self.batch_analyzer
        UploadHandler.file_watcher = self.file_watcher
        UploadHandler.upload_dir = self.upload_dir
        UploadHandler.external_feedback_loop = self.external_feedback_loop

    def start(self) -> None:
        """Start the web server (background thread)."""
        if self._server is not None:
            return

        self._server = ThreadingHTTPServer((self.host, self.port), UploadHandler)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._serve_forever, daemon=True)
        self._thread.start()

    def _serve_forever(self) -> None:
        assert self._server is not None
        while not self._stop_event.is_set():
            self._server.handle_request()

    def stop(self) -> None:
        """Stop the web server."""
        self._stop_event.set()
        if self._server is not None:
            try:
                self._server.server_close()
            except Exception:
                pass
        self.file_watcher.stop()

    def get_url(self) -> str:
        """Return the server URL."""
        return f"http://{self.host}:{self.port}"

    def get_stats(self) -> dict[str, Any]:
        """Return combined statistics."""
        stats: dict[str, Any] = {
            "server_url": self.get_url(),
            "batch": self.batch_analyzer.get_stats().to_dict(),
            "watcher": self.file_watcher.get_stats().to_dict(),
        }
        if self.external_feedback_loop is not None:
            stats["external_feedback"] = self.external_feedback_loop.get_stats()
        return stats


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_web_upload_server(
    state_dir: Path | str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    external_feedback_loop: ExternalFeedbackLoop | None = None,
) -> WebUploadServer:
    """Create a web upload server."""
    return WebUploadServer(
        state_dir=state_dir,
        host=host,
        port=port,
        external_feedback_loop=external_feedback_loop,
    )


__all__ = [
    "UploadHandler",
    "WebUploadServer",
    "create_web_upload_server",
    "HTML_TEMPLATE",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_UPLOAD_DIR",
]
