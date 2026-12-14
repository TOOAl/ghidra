"""
Phase 14: Desktop GUI 테스트.

Tkinter 기반 데스크톱 GUI 모듈의 import 및 WebClient 통신을 테스트한다.
GUI 화면 표시는 테스트 환경에서 불필요하므로, 모듈 로드와 웹 클라이언트
기능에 집중한다.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_desktop_gui_import() -> None:
    """데스크톱 GUI 모듈이 임포트 오류 없이 로드된다."""
    from brain_engine.ghidra_learning.desktop_gui import (  # noqa: F401
        WEB_SERVER_BASE,
        WEB_SERVER_HOST,
        WEB_SERVER_PORT,
        BrainDesktopGUI,
        WebClient,
    )
    assert WEB_SERVER_PORT == 8766
    assert WEB_SERVER_HOST == "127.0.0.1"
    assert WEB_SERVER_BASE == "http://127.0.0.1:8766"


def test_web_client_creation() -> None:
    """WebClient가 생성된다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient()
    assert client.base_url == "http://127.0.0.1:8766"

    client_custom = WebClient(base_url="http://localhost:9999")
    assert client_custom.base_url == "http://localhost:9999"


def test_web_client_is_available_false_when_no_server() -> None:
    """서버가 실행 중이지 않으면 is_available()이 False를 반환한다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient(base_url="http://127.0.0.1:19999")
    assert client.is_available() is False


def test_web_client_get_stats_returns_dict() -> None:
    """서버가 없으면 get_stats()가 빈 딕셔너리를 반환한다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient(base_url="http://127.0.0.1:19999")
    stats = client.get_stats()
    assert isinstance(stats, dict)


def test_web_client_get_jobs_returns_list() -> None:
    """서버가 없으면 get_jobs()가 빈 리스트를 반환한다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient(base_url="http://127.0.0.1:19999")
    jobs = client.get_jobs()
    assert isinstance(jobs, list)


def test_web_client_send_chat_returns_none_when_no_server() -> None:
    """서버가 없으면 send_chat()이 None을 반환한다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient(base_url="http://127.0.0.1:19999")
    result = client.send_chat("안녕")
    assert result is None


def test_web_client_start_watcher_returns_none_when_no_server() -> None:
    """서버가 없으면 start_watcher()가 None을 반환한다."""
    from brain_engine.ghidra_learning.desktop_gui import WebClient

    client = WebClient(base_url="http://127.0.0.1:19999")
    result = client.start_watcher("/tmp", "*")
    assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
