#!/usr/bin/env python3
"""
Phase 14: Desktop GUI - Tkinter-Based Desktop Application.

외장 하드에서 직접 실행 가능한 데스크톱 GUI 애플리케이션.
웹 서버(포트 8766)와 연동하여 다음과 같은 기능을 제공한다:

  - 파일 선택 및 일괄 분석 (배치 분석기 연동)
  - 실시간 파일 감시 상태 표시 (파일 감시기 연동)
  - 두뇌 대화창 (채팅 API 연동)
  - 작업 상태 및 시스템 로그 표시
  - 웹 업로드 서버 시작/중지

순수 Python 표준 라이브러리(tkinter)만 사용. 외부 의존성 없음.
tkinter가 없는 환경에서도 WebClient 등은 import하여 사용할 수 있다.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# tkinter 조건부 import (GUI 없이도 모듈 로드 가능)
# ---------------------------------------------------------------------------

_TK_AVAILABLE: bool = False

try:  # noqa: SIM105
    from tkinter import (  # noqa: F401
        BOTH,
        BOTTOM,
        DISABLED,
        END,
        LEFT,
        NORMAL,
        RIGHT,
        TOP,
        Button,
        Entry,
        Frame,
        Label,
        Listbox,
        Message,
        Scrollbar,
        Text,
        Tk,
        W,
        X,
        Y,
        filedialog,
        messagebox,
        ttk,
    )
    _TK_AVAILABLE = True
except ModuleNotFoundError:
    # tkinter가 없는 환경: 더미 클래스 제공 (import만 가능, GUI는 실행 불가)
    class _DummyTk:
        def __getattr__(self, name: str) -> Any:
            raise RuntimeError(
                "tkinter가 설치되지 않아 데스크톱 GUI를 사용할 수 없습니다. "
                "Python의 tkinter 패키지를 설치하세요."
            )

    Tk = _DummyTk()  # type: ignore[assignment]
    Button = _DummyTk()  # type: ignore[assignment]
    Entry = _DummyTk()  # type: ignore[assignment]
    Frame = _DummyTk()  # type: ignore[assignment]
    Label = _DummyTk()  # type: ignore[assignment]
    Listbox = _DummyTk()  # type: ignore[assignment]
    Scrollbar = _DummyTk()  # type: ignore[assignment]
    Text = _DummyTk()  # type: ignore[assignment]
    filedialog = _DummyTk()  # type: ignore[assignment]
    messagebox = _DummyTk()  # type: ignore[assignment]
    ttk = _DummyTk()  # type: ignore[assignment]
    BOTH = BOTTOM = DISABLED = END = LEFT = NORMAL = RIGHT = TOP = W = X = Y = ""  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

WEB_SERVER_PORT: int = 8766
WEB_SERVER_HOST: str = "127.0.0.1"
WEB_SERVER_BASE: str = f"http://{WEB_SERVER_HOST}:{WEB_SERVER_PORT}"

UPDATE_INTERVAL_MS: int = 3000  # 상태 갱신 주기 (ms)

# ---------------------------------------------------------------------------
# 웹 서버 클라이언트
# ---------------------------------------------------------------------------


class WebClient:
    """웹 업로드 서버와 통신하는 클라이언트."""

    def __init__(self, base_url: str = WEB_SERVER_BASE) -> None:
        self.base_url = base_url

    def _get(self, path: str, timeout: float = 5.0) -> dict | None:
        try:
            req = urllib.request.Request(f"{self.base_url}{path}")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _post(self, path: str, data: dict | None = None, timeout: float = 10.0) -> dict | None:
        try:
            body = json.dumps(data or {}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}{path}",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def is_available(self) -> bool:
        """서버가 실행 중인지 확인."""
        return self._get("/stats") is not None

    def get_stats(self) -> dict:
        return self._get("/stats") or {}

    def get_jobs(self) -> list:
        return self._get("/jobs") or []

    def get_job(self, job_id: str) -> dict | None:
        return self._get(f"/job/{job_id}")

    def get_watcher_status(self) -> dict:
        return self._get("/watcher") or {}

    def get_logs(self) -> list:
        return self._get("/logs") or []

    def start_watcher(self, directory: str, pattern: str = "*") -> dict | None:
        return self._post("/watcher/start", {"directory": directory, "pattern": pattern})

    def stop_watcher(self) -> dict | None:
        return self._post("/watcher/stop")

    def send_chat(self, message: str) -> dict | None:
        return self._post("/chat", {"message": message})

    def start_batch(self, file_paths: list[str]) -> dict | None:
        return self._post("/batch", {"files": file_paths})


# ---------------------------------------------------------------------------
# 데스크톱 GUI 애플리케이션
# ---------------------------------------------------------------------------


class BrainDesktopGUI:
    """AI Brain 데스크톱 GUI 메인 애플리케이션."""

    def __init__(self, root: Any) -> None:
        if not _TK_AVAILABLE:
            raise RuntimeError(
                "tkinter가 설치되지 않아 데스크톱 GUI를 사용할 수 없습니다. "
                "Python의 tkinter 패키지를 설치하세요."
            )
        self.root = root
        self.root.title("AI Brain - External Drive Desktop GUI")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)

        self.web_client = WebClient()
        self.batch_analyzer: Any | None = None
        self.file_watcher: Any | None = None
        self.state_dir: Path | None = None

        self._web_server_process: subprocess.Popen | None = None
        self._update_job: str | None = None

        self._setup_ui()
        self._check_server_status()
        self._start_periodic_update()

    # ------------------------------------------------------------------
    # UI 구성
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        # 스타일
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # 메인 프레임
        main = Frame(self.root, bg="#0a0a0a")
        main.pack(fill=BOTH, expand=True)

        # === 헤더 ===
        header = Frame(main, bg="#111", height=50)
        header.pack(fill=X, side=TOP)
        header.pack_propagate(False)

        Label(
            header, text="🧠 AI BRAIN", bg="#111", fg="#00ff41",
            font=("Courier New", 16, "bold"),
        ).pack(side=LEFT, padx=20, pady=10)

        self.server_status_label = Label(
            header, text="서버: 연결 안 됨", bg="#111", fg="#ff4444",
            font=("Courier New", 10),
        )
        self.server_status_label.pack(side=RIGHT, padx=20, pady=10)

        btn_frame = Frame(header, bg="#111")
        btn_frame.pack(side=RIGHT, padx=10, pady=10)

        Button(
            btn_frame, text="웹 서버 시작", command=self._start_web_server,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=10, pady=5,
        ).pack(side=LEFT, padx=5)

        Button(
            btn_frame, text="새로고침", command=self._refresh_all,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=10, pady=5,
        ).pack(side=LEFT, padx=5)

        # === 본문 (3개 패널) ===
        body = Frame(main, bg="#0a0a0a")
        body.pack(fill=BOTH, expand=True, padx=10, pady=10)

        # 좌측: 파일 업로드 및 배치 분석
        left = Frame(body, bg="#050505", width=320)
        left.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 5))
        left.pack_propagate(False)

        self._build_upload_panel(left)

        # 중괄: 두뇌 대화창
        center = Frame(body, bg="#050505", width=360)
        center.pack(side=LEFT, fill=BOTH, expand=True, padx=5)
        center.pack_propagate(False)

        self._build_chat_panel(center)

        # 우측: 작업 상태 및 시스템 로그
        right = Frame(body, bg="#050505", width=300)
        right.pack(side=RIGHT, fill=Y, padx=(5, 0))
        right.pack_propagate(False)

        self._build_status_panel(right)

        # === 상태 바 ===
        status_bar = Frame(main, bg="#111", height=25)
        status_bar.pack(fill=X, side=BOTTOM)
        status_bar.pack_propagate(False)

        self.status_var = Label(
            status_bar, text="준비", bg="#111", fg="#888",
            font=("Courier New", 9), anchor=W,
        )
        self.status_var.pack(side=LEFT, padx=10, pady=3)

    def _build_upload_panel(self, parent: Any) -> None:
        """파일 업로드 및 배치 분석 패널."""
        Label(
            parent, text="📁 파일 업로드 및 일괄 분석",
            bg="#050505", fg="#00ff41", font=("Courier New", 12, "bold"),
        ).pack(pady=(10, 5))

        Label(
            parent, text="분석할 파일을 선택하세요",
            bg="#050505", fg="#888", font=("Courier New", 9),
        ).pack(pady=(0, 10))

        # 파일 목록
        list_frame = Frame(parent, bg="#050505")
        list_frame.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

        scroll = Scrollbar(list_frame)
        scroll.pack(side=RIGHT, fill=Y)

        self.file_listbox = Listbox(
            parent, bg="#000", fg="#00ff41",
            selectbackground="#003300", selectforeground="#00ff41",
            font=("Courier New", 9), yscrollcommand=scroll.set,
        )
        self.file_listbox.pack(side=LEFT, fill=BOTH, expand=True)
        scroll.config(command=self.file_listbox.yview)

        # 버튼들
        btn_frame = Frame(parent, bg="#050505")
        btn_frame.pack(fill=X, padx=10, pady=(0, 10))

        Button(
            btn_frame, text="파일 추가", command=self._add_files,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=10, pady=5,
        ).pack(side=LEFT, padx=5, pady=5)

        Button(
            btn_frame, text="선택 제거", command=self._remove_selected,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=10, pady=5,
        ).pack(side=LEFT, padx=5, pady=5)

        Button(
            btn_frame, text="전체 제거", command=self._clear_files,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=10, pady=5,
        ).pack(side=LEFT, padx=5, pady=5)

        Button(
            btn_frame, text="배치 분석 시작", command=self._start_batch_analysis,
            bg="#003300", fg="#00ff41", font=("Courier New", 10, "bold"),
            relief="flat", padx=15, pady=8,
        ).pack(fill=X, padx=10, pady=(0, 10))

        # 진행도
        self.progress_var = Label(
            parent, text="대기 중", bg="#050505", fg="#888",
            font=("Courier New", 9),
        )
        self.progress_var.pack(pady=(0, 10))

        self.progress_bar = ttk.Progressbar(
            parent, orient="horizontal", length=280, mode="determinate",
        )
        self.progress_bar.pack(padx=10, pady=(0, 10))

    def _build_chat_panel(self, parent: Any) -> None:
        """두뇌 대화창 패널."""
        Label(
            parent, text="💬 두뇌 대화창",
            bg="#050505", fg="#00ff41", font=("Courier New", 12, "bold"),
        ).pack(pady=(10, 5))

        # 채팅 윈도우
        chat_frame = Frame(parent, bg="#050505")
        chat_frame.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

        scroll = Scrollbar(chat_frame)
        scroll.pack(side=RIGHT, fill=Y)

        self.chat_window = Text(
            chat_frame, bg="#050505", fg="#00ff41",
            font=("Courier New", 9), wrap="word",
            yscrollcommand=scroll.set, state=DISABLED,
        )
        self.chat_window.pack(side=LEFT, fill=BOTH, expand=True)
        scroll.config(command=self.chat_window.yview)

        # 입력 영역
        input_frame = Frame(parent, bg="#050505")
        input_frame.pack(fill=X, padx=10, pady=(0, 10))

        self.chat_input = Entry(
            input_frame, bg="#000", fg="#00ff41",
            font=("Courier New", 9), insertbackground="#00ff41",
        )
        self.chat_input.pack(side=LEFT, fill=X, expand=True, padx=(0, 5))
        self.chat_input.bind("<Return>", lambda e: self._send_chat())

        Button(
            input_frame, text="전송", command=self._send_chat,
            bg="#003300", fg="#00ff41", font=("Courier New", 9),
            relief="flat", padx=15, pady=3,
        ).pack(side=RIGHT)

        # 초기 메시지
        self._add_chat_message("system", "두뇌가 초기화되었습니다. 명령을 입력하세요.")

    def _build_status_panel(self, parent: Any) -> None:
        """작업 상태 및 시스템 로그 패널."""
        # 작업 상태
        Label(
            parent, text="🔄 작업 상태",
            bg="#050505", fg="#00ff41", font=("Courier New", 12, "bold"),
        ).pack(pady=(10, 5))

        self.jobs_listbox = Listbox(
            parent, bg="#000", fg="#00ff41",
            font=("Courier New", 8), height=8,
        )
        self.jobs_listbox.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

        # 통계 카드
        stats_frame = Frame(parent, bg="#050505")
        stats_frame.pack(fill=X, padx=10, pady=(0, 10))

        self.stat_confidence = Label(
            stats_frame, text="신뢰도: --", bg="#050505", fg="#00ff41",
            font=("Courier New", 9), anchor=W,
        )
        self.stat_confidence.pack(fill=X, pady=1)

        self.stat_latency = Label(
            stats_frame, text="지연: --", bg="#050505", fg="#00ff41",
            font=("Courier New", 9), anchor=W,
        )
        self.stat_latency.pack(fill=X, pady=1)

        self.stat_jobs = Label(
            stats_frame, text="작업: 0", bg="#050505", fg="#00ff41",
            font=("Courier New", 9), anchor=W,
        )
        self.stat_jobs.pack(fill=X, pady=1)

        # 파일 감시
        Label(
            parent, text="👁️ 파일 감시",
            bg="#050505", fg="#00ff41", font=("Courier New", 12, "bold"),
        ).pack(pady=(10, 5))

        self.watcher_status = Label(
            parent, text="감시 중지됨", bg="#050505", fg="#ff4444",
            font=("Courier New", 9),
        )
        self.watcher_status.pack(pady=5)

        watcher_btn_frame = Frame(parent, bg="#050505")
        watcher_btn_frame.pack(fill=X, padx=10, pady=(0, 10))

        Button(
            watcher_btn_frame, text="폴더 선택", command=self._select_watch_dir,
            bg="#003300", fg="#00ff41", font=("Courier New", 8),
            relief="flat", padx=8, pady=3,
        ).pack(side=LEFT, padx=2)

        Button(
            watcher_btn_frame, text="감시 시작", command=self._start_watcher,
            bg="#003300", fg="#00ff41", font=("Courier New", 8),
            relief="flat", padx=8, pady=3,
        ).pack(side=LEFT, padx=2)

        Button(
            watcher_btn_frame, text="중지", command=self._stop_watcher,
            bg="#003300", fg="#00ff41", font=("Courier New", 8),
            relief="flat", padx=8, pady=3,
        ).pack(side=LEFT, padx=2)

        # 시스템 로그
        Label(
            parent, text="📋 시스템 로그",
            bg="#050505", fg="#00ff41", font=("Courier New", 12, "bold"),
        ).pack(pady=(10, 5))

        log_frame = Frame(parent, bg="#050505")
        log_frame.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

        log_scroll = Scrollbar(log_frame)
        log_scroll.pack(side=RIGHT, fill=Y)

        self.log_window = Text(
            log_frame, bg="#000", fg="#888",
            font=("Courier New", 8), wrap="word",
            yscrollcommand=log_scroll.set, state=DISABLED,
        )
        self.log_window.pack(side=LEFT, fill=BOTH, expand=True)
        log_scroll.config(command=self.log_window.yview)

    # ------------------------------------------------------------------
    # 이벤트 핸들러
    # ------------------------------------------------------------------

    def _add_chat_message(self, msg_type: str, text: str) -> None:
        self.chat_window.config(state=NORMAL)
        prefix = {"user": "👤 사용자: ", "brain": "🧠 두뇌: ", "system": "⚙️ 시스템: "}.get(msg_type, "")
        self.chat_window.insert(END, f"{prefix}{text}\n")
        self.chat_window.config(state=DISABLED)
        self.chat_window.see(END)

    def _add_log_message(self, text: str) -> None:
        self.log_window.config(state=NORMAL)
        self.log_window.insert(END, f"{text}\n")
        self.log_window.config(state=DISABLED)
        self.log_window.see(END)

    def _set_status(self, text: str) -> None:
        self.status_var.config(text=text)

    def _check_server_status(self) -> None:
        """웹 서버 연결 상태 확인."""
        if self.web_client.is_available():
            self.server_status_label.config(text="서버: 연결됨", fg="#00ff41")
            self._set_status("웹 서버 연결됨")
        else:
            self.server_status_label.config(text="서버: 연결 안 됨", fg="#ff4444")
            self._set_status("웹 서버 미연결")

    def _start_web_server(self) -> None:
        """웹 업로드 서버 시작."""
        if self.web_client.is_available():
            messagebox.showinfo("알림", "웹 서버가 이미 실행 중입니다.")
            return

        # launch_brain.py 또는 web_upload_server.py 시작
        server_script = Path(__file__).resolve().parents[2] / "launch_brain.py"
        if not server_script.exists():
            server_script = Path(__file__).resolve().parents[2] / "brain_engine" / "ghidra_learning" / "web_upload_server.py"

        try:
            self._web_server_process = subprocess.Popen(
                [sys.executable, str(server_script), "--port", str(WEB_SERVER_PORT)],
                cwd=Path(__file__).resolve().parents[2],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._set_status("웹 서버 시작 중...")
            self.root.after(2000, self._check_server_status)
        except Exception as exc:
            messagebox.showerror("오류", f"웹 서버 시작 실패: {exc}")
            self._add_log_message(f"웹 서버 시작 오류: {exc}")

    def _refresh_all(self) -> None:
        """모든 상태 새로고침."""
        self._check_server_status()
        if self.web_client.is_available():
            self._update_stats()
            self._update_jobs()
            self._update_watcher()
            self._update_logs()

    def _start_periodic_update(self) -> None:
        """주기적 상태 갱신."""
        self._refresh_all()
        self._update_job = self.root.after(UPDATE_INTERVAL_MS, self._start_periodic_update)

    def _update_stats(self) -> None:
        """통계 표시 업데이트."""
        stats = self.web_client.get_stats()
        if not stats:
            return

        qm = stats.get("quality_metrics", {})
        conf = qm.get("avg_confidence", 0)
        lat = qm.get("avg_latency_ms", 0)
        total = stats.get("analyses_recorded", 0)

        self.stat_confidence.config(text=f"신뢰도: {conf:.2f}")
        self.stat_latency.config(text=f"지연: {lat:.1f}ms")
        self.stat_jobs.config(text=f"작업: {total}")

    def _update_jobs(self) -> None:
        """작업 목록 업데이트."""
        jobs = self.web_client.get_jobs()
        self.jobs_listbox.delete(0, END)
        for job in jobs:
            job_id = job.get("job_id", "unknown")
            status = job.get("status", "unknown")
            progress = job.get("progress_percent", 0)
            self.jobs_listbox.insert(
                END, f"{job_id} - {status} ({progress}%)"
            )

    def _update_watcher(self) -> None:
        """파일 감시 상태 업데이트."""
        status = self.web_client.get_watcher_status()
        if status.get("running"):
            self.watcher_status.config(text="감시 중", fg="#00ff41")
        else:
            self.watcher_status.config(text="감시 중지됨", fg="#ff4444")

    def _update_logs(self) -> None:
        """시스템 로그 업데이트."""
        logs = self.web_client.get_logs()
        if logs:
            current = self.log_window.get("1.0", END).strip()
            new_logs = [log_entry for log_entry in logs if log_entry not in current.split("\n")]
            if new_logs:
                self.log_window.config(state=NORMAL)
                for log in new_logs[-10:]:
                    self.log_window.insert(END, f"{log}\n")
                self.log_window.config(state=DISABLED)
                self.log_window.see(END)

    # ------------------------------------------------------------------
    # 액션 핸들러
    # ------------------------------------------------------------------

    def _add_files(self) -> None:
        """파일 추가."""
        files = filedialog.askopenfilenames(
            title="분석할 파일 선택",
            filetypes=[
                ("모든 파일", "*.*"),
                ("바이너리", "*.exe *.dll *.bin *.elf *.o"),
                ("Python 소스", "*.py"),
                ("텍스트", "*.txt *.json"),
            ],
        )
        for f in files:
            if f not in self.file_listbox.get(0, END):
                self.file_listbox.insert(END, f)
        self._set_status(f"파일 {len(files)}개 추가")

    def _remove_selected(self) -> None:
        """선택된 파일 제거."""
        selection = self.file_listbox.curselection()
        for idx in reversed(selection):
            self.file_listbox.delete(idx)

    def _clear_files(self) -> None:
        """전체 파일 제거."""
        self.file_listbox.delete(0, END)

    def _start_batch_analysis(self) -> None:
        """배치 분석 시작."""
        files = list(self.file_listbox.get(0, END))
        if not files:
            messagebox.showwarning("경고", "분석할 파일이 없습니다.")
            return

        if not self.web_client.is_available():
            messagebox.showerror("오류", "웹 서버가 실행 중이지 않습니다.")
            return

        self.progress_var.config(text="분석 중...")
        self.progress_bar["value"] = 0

        def run_batch() -> None:
            try:
                result = self.web_client.start_batch(files)
                if result and result.get("success"):
                    job_id = result.get("job_id")
                    self.root.after(0, lambda: self._add_chat_message(
                        "system", f"배치 작업 시작: {job_id} ({result.get('file_count')}개 파일)"
                    ))
                    self._poll_job(job_id)
                else:
                    self.root.after(0, lambda: self._add_chat_message(
                        "system", "배치 분석 시작 실패"
                    ))
                    self.root.after(0, lambda: self.progress_var.config(text="실패"))
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda m=err_msg: self._add_chat_message(
                    "system", f"오류: {m}"
                ))

        threading.Thread(target=run_batch, daemon=True).start()

    def _poll_job(self, job_id: str) -> None:
        """작업 상태 폴링."""
        def poll() -> None:
            for _ in range(60):  # 최대 2분
                time.sleep(2)
                job = self.web_client.get_job(job_id)
                if job:
                    status = job.get("status", "unknown")
                    progress = job.get("progress_percent", 0)
                    self.root.after(0, lambda p=progress: self.progress_bar.config(value=p))
                    self.root.after(0, lambda s=status, p=progress: self.progress_var.config(text=f"{s} ({p}%)"))
                    if status in ("completed", "failed", "cancelled"):
                        self.root.after(0, lambda jid=job_id, s=status: self._add_chat_message(
                            "system", f"작업 {jid} 완료: {s}"
                        ))
                        return
                else:
                    break

        threading.Thread(target=poll, daemon=True).start()

    def _send_chat(self) -> None:
        """채팅 전송."""
        text = self.chat_input.get().strip()
        if not text:
            return
        self.chat_input.delete(0, END)
        self._add_chat_message("user", text)

        def send() -> None:
            result = self.web_client.send_chat(text)
            if result:
                response = result.get("response", "응답 없음")
                self.root.after(0, lambda: self._add_chat_message("brain", response))
            else:
                self.root.after(0, lambda: self._add_chat_message(
                    "system", "채팅 전송 실패 (서버 연결 확인)"
                ))

        threading.Thread(target=send, daemon=True).start()

    def _select_watch_dir(self) -> None:
        """감시 폴더 선택."""
        directory = filedialog.askdirectory(title="감시할 폴더 선택")
        if directory:
            self._watch_dir = directory
            self._set_status(f"감시 폴더: {directory}")

    def _start_watcher(self) -> None:
        """파일 감시 시작."""
        directory = getattr(self, "_watch_dir", None)
        if not directory:
            messagebox.showwarning("경고", "감시할 폴더를 먼저 선택하세요.")
            return

        if not self.web_client.is_available():
            messagebox.showerror("오류", "웹 서버가 실행 중이지 않습니다.")
            return

        result = self.web_client.start_watcher(directory, "*")
        if result:
            self.watcher_status.config(text="감시 중", fg="#00ff41")
            self._add_chat_message("system", f"파일 감시 시작: {directory}")
        else:
            messagebox.showerror("오류", "파일 감시 시작 실패")

    def _stop_watcher(self) -> None:
        """파일 감시 중지."""
        result = self.web_client.stop_watcher()
        if result:
            self.watcher_status.config(text="감시 중지됨", fg="#ff4444")
            self._add_chat_message("system", "파일 감시 중지")


# ---------------------------------------------------------------------------
# 메인 진입점
# ---------------------------------------------------------------------------


def main() -> None:
    root = Tk()
    BrainDesktopGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
