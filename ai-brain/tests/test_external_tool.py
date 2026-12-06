"""
단위 테스트: ExternalToolManager (외부 도구 연동)

검증 항목:
  - 도구 등록 및 조회
  - 도구 사용 가능 여부 확인
  - 계산기 도구 실행 (안전한 수식)
  - 위험한 수식 차단
  - 파일 읽기/쓰기 (안전 작업 디렉토리 내)
  - 호출 제한
  - 감사 로그
  - 통계 조회
  - 상태 직렬화/복원
  - 스레드 안전성
"""

from __future__ import annotations

import os
import tempfile
import threading

import pytest

from brain_engine.external_tool import (
    ExternalToolManager,
    ToolCallResult,
    ToolPermission,
)


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_external_tool_instantiation():
    etm = ExternalToolManager()
    assert etm is not None
    assert "calculator" in etm.list_tools()


def test_external_tool_with_workspace():
    with tempfile.TemporaryDirectory() as tmpdir:
        etm = ExternalToolManager(safe_workspace=tmpdir)
        assert etm.safe_workspace is not None


# ---------------------------------------------------------------------------
# 도구 등록
# ---------------------------------------------------------------------------


def test_register_tool():
    etm = ExternalToolManager()
    etm.register_tool("test_tool", ToolPermission(tool_name="test_tool", allowed=True))
    assert "test_tool" in etm.list_tools()


def test_unregister_tool():
    etm = ExternalToolManager()
    etm.register_tool("temp", ToolPermission(tool_name="temp", allowed=True))
    assert etm.unregister_tool("temp") is True
    assert "temp" not in etm.list_tools()


def test_is_tool_allowed():
    etm = ExternalToolManager()
    assert etm.is_tool_allowed("calculator") is True
    assert etm.is_tool_allowed("nonexistent") is False


# ---------------------------------------------------------------------------
# 계산기 도구
# ---------------------------------------------------------------------------


def test_calculator_add():
    etm = ExternalToolManager()
    result = etm.call_tool("calculator", {"expression": "2 + 3"})
    assert result.success is True
    assert result.output == "5"


def test_calculator_complex():
    etm = ExternalToolManager()
    result = etm.call_tool("calculator", {"expression": "(10 - 3) * 2 + 1"})
    assert result.success is True
    assert result.output == "15"


def test_calculator_division():
    etm = ExternalToolManager()
    result = etm.call_tool("calculator", {"expression": "10 / 4"})
    assert result.success is True
    assert result.output == "2.5"


def test_calculator_empty_expression():
    etm = ExternalToolManager()
    result = etm.call_tool("calculator", {"expression": ""})
    assert result.success is False


def test_calculator_dangerous_chars():
    etm = ExternalToolManager()
    result = etm.call_tool("calculator", {"expression": "__import__('os')"})
    assert result.success is False


def test_calculator_unknown_tool():
    etm = ExternalToolManager()
    result = etm.call_tool("nonexistent", {})
    assert result.success is False


# ---------------------------------------------------------------------------
# 웹 검색 (인터페이스만)
# ---------------------------------------------------------------------------


def test_web_search_interface():
    etm = ExternalToolManager()
    result = etm.call_tool("web_search", {"query": "테스트"})
    assert result.success is True
    assert "테스트" in result.output


# ---------------------------------------------------------------------------
# 파일 읽기/쓰기
# ---------------------------------------------------------------------------


def test_file_write_and_read():
    with tempfile.TemporaryDirectory() as tmpdir:
        etm = ExternalToolManager(safe_workspace=tmpdir)
        file_path = os.path.join(tmpdir, "test.txt")

        # 쓰기
        write_result = etm.call_tool(
            "file_write", {"path": file_path, "content": "안녕하세요"}
        )
        assert write_result.success is True

        # 읽기
        read_result = etm.call_tool("file_read", {"path": file_path})
        assert read_result.success is True
        assert read_result.output == "안녕하세요"


def test_file_read_nonexistent():
    with tempfile.TemporaryDirectory() as tmpdir:
        etm = ExternalToolManager(safe_workspace=tmpdir)
        result = etm.call_tool("file_read", {"path": os.path.join(tmpdir, "no.txt")})
        assert result.success is False


def test_file_write_outside_workspace():
    etm = ExternalToolManager(safe_workspace="/tmp/safe_ws")
    result = etm.call_tool(
        "file_write", {"path": "/etc/passwd", "content": "hack"}
    )
    assert result.success is False


# ---------------------------------------------------------------------------
# 호출 제한
# ---------------------------------------------------------------------------


def test_rate_limit():
    etm = ExternalToolManager()
    # 계산기 도구의 호출 제한을 2회/분으로 낮춤
    perm = etm.get_tool_permission("calculator")
    assert perm is not None
    perm.max_calls_per_minute = 2

    r1 = etm.call_tool("calculator", {"expression": "1 + 1"})
    r2 = etm.call_tool("calculator", {"expression": "2 + 2"})
    assert r1.success is True
    assert r2.success is True
    r3 = etm.call_tool("calculator", {"expression": "3 + 3"})
    assert r3.success is False
    assert "호출 제한" in r3.error


# ---------------------------------------------------------------------------
# 감사 로그
# ---------------------------------------------------------------------------


def test_audit_log():
    etm = ExternalToolManager()
    etm.call_tool("calculator", {"expression": "1 + 1"}, user_id="user1")
    logs = etm.get_audit_log()
    assert len(logs) >= 1
    assert logs[-1].tool_name == "calculator"
    assert logs[-1].user_id == "user1"


def test_audit_log_filter():
    etm = ExternalToolManager()
    etm.call_tool("calculator", {"expression": "1 + 1"})
    etm.call_tool("web_search", {"query": "test"})
    calc_logs = etm.get_audit_log(tool_name="calculator")
    assert all(l.tool_name == "calculator" for l in calc_logs)


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def test_get_stats():
    etm = ExternalToolManager()
    etm.call_tool("calculator", {"expression": "1 + 1"})
    etm.call_tool("calculator", {"expression": "2 + 2"})
    stats = etm.get_stats()
    assert stats["registered_tools"] >= 1
    assert stats["total_calls"] >= 2


# ---------------------------------------------------------------------------
# 상태 직렬화/복원
# ---------------------------------------------------------------------------


def test_state_roundtrip():
    etm = ExternalToolManager()
    etm.call_tool("calculator", {"expression": "1 + 1"})
    state = etm.to_dict()
    assert "tools" in state

    etm2 = ExternalToolManager()
    etm2.set_state(state)
    assert "calculator" in etm2.list_tools()


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety():
    etm = ExternalToolManager()
    errors = []

    def worker(tid):
        try:
            for i in range(10):
                etm.call_tool("calculator", {"expression": f"{tid} + {i}"})
        except Exception as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
