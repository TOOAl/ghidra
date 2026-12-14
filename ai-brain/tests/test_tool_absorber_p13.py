"""
Phase 13-Extended: Tool Absorber tests.

GitHub 도구 흡수 및 사용 능력 검증.

테스트 항목:
  1. ToolRecord 직렬화/역직렬화
  2. ToolRegistry: 등록, 조회, 상태 업데이트, auto_feed 토글, 통계
  3. StaticScanner: 안전한 코드/위험 코드 탐지
  4. SandboxExecutor: 안전한 코드 실행, 위험 코드 차단
  5. ToolAdapter: 모듈 로드 및 함수 호출
  6. ToolAbsorber: 연결 제어 (disconnect_all/connect), 도구 발견, 흡수, 실행
  7. auto_feed 기본 False (안전 우선)
  8. create_tool_absorber 팩토리 함수
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.self_learning.external_feedback_loop import (  # noqa: E402
    create_external_feedback_loop,
)
from brain_engine.self_learning.tool_absorber import (  # noqa: E402
    DEFAULT_AUTO_FEED,
    DownloadManager,
    SandboxExecutor,
    StaticScanner,
    ToolAbsorber,
    ToolRecord,
    ToolRegistry,
    create_tool_absorber,
)

# ---------------------------------------------------------------------------
# ToolRecord tests
# ---------------------------------------------------------------------------


def test_tool_record_serialization() -> None:
    """ToolRecord가 딕셔너리로 직렬화/역직렬화된다."""
    tool = ToolRecord(
        tool_id="test_123",
        name="Test Tool",
        source_url="https://github.com/owner/repo",
        source_type="github",
        version="1.0.0",
        checksum="abc123def",
        installed_path="/tools/test_123",
        status="integrated",
        auto_feed=False,
        performance={"avg_exec_ms": 5.5},
        execution_count=10,
        error_count=1,
        metadata={"owner": "owner", "repo": "repo"},
    )
    d = tool.to_dict()
    assert d["tool_id"] == "test_123"
    assert d["name"] == "Test Tool"
    assert d["auto_feed"] is False
    assert d["execution_count"] == 10

    restored = ToolRecord.from_dict(d)
    assert restored.tool_id == "test_123"
    assert restored.auto_feed is False
    assert restored.execution_count == 10
    assert restored.metadata == {"owner": "owner", "repo": "repo"}


# ---------------------------------------------------------------------------
# ToolRegistry tests
# ---------------------------------------------------------------------------


def test_tool_registry_register_get(tmp_path: Path) -> None:
    """도구가 등록되고 조회된다."""
    reg = ToolRegistry(tmp_path)
    tool = ToolRecord(
        tool_id="t1",
        name="Tool 1",
        source_url="https://github.com/o/r",
        source_type="github",
        version="1.0",
        checksum="abc",
        installed_path="/tools/t1",
        status="downloaded",
        auto_feed=False,
    )
    reg.register(tool)
    fetched = reg.get_tool("t1")
    assert fetched is not None
    assert fetched.name == "Tool 1"
    assert fetched.auto_feed is False


def test_tool_registry_list_by_status(tmp_path: Path) -> None:
    """상태별로 도구를 필터링 조회한다."""
    reg = ToolRegistry(tmp_path)
    for i, status in enumerate(["downloaded", "integrated", "rejected"]):
        reg.register(
            ToolRecord(
                tool_id=f"t{i}",
                name=f"Tool {i}",
                source_url=f"https://github.com/o/r{i}",
                source_type="github",
                version="1.0",
                checksum="abc",
                installed_path=f"/tools/t{i}",
                status=status,
                auto_feed=False,
            )
        )
    integrated = reg.list_tools(status="integrated")
    assert len(integrated) == 1
    assert integrated[0].tool_id == "t1"


def test_tool_registry_auto_feed(tmp_path: Path) -> None:
    """auto_feed를 토글할 수 있다 (기본 False)."""
    reg = ToolRegistry(tmp_path)
    reg.register(
        ToolRecord(
            tool_id="t1",
            name="Tool 1",
            source_url="https://github.com/o/r",
            source_type="github",
            version="1.0",
            checksum="abc",
            installed_path="/tools/t1",
            status="downloaded",
            auto_feed=False,
        )
    )
    assert reg.get_tool("t1").auto_feed is False

    reg.set_auto_feed("t1", True)
    assert reg.get_tool("t1").auto_feed is True

    reg.set_auto_feed("t1", False)
    assert reg.get_tool("t1").auto_feed is False


def test_tool_registry_stats(tmp_path: Path) -> None:
    """레지스트리 통계가 반환된다."""
    reg = ToolRegistry(tmp_path)
    reg.register(
        ToolRecord(
            tool_id="t1",
            name="Tool 1",
            source_url="https://github.com/o/r",
            source_type="github",
            version="1.0",
            checksum="abc",
            installed_path="/tools/t1",
            status="integrated",
            auto_feed=True,
        )
    )
    reg.register(
        ToolRecord(
            tool_id="t2",
            name="Tool 2",
            source_url="https://github.com/o/r2",
            source_type="github",
            version="1.0",
            checksum="def",
            installed_path="/tools/t2",
            status="rejected",
            auto_feed=False,
        )
    )
    stats = reg.get_stats()
    assert stats["total_tools"] == 2
    assert stats["auto_feed_enabled"] == 1
    assert stats["auto_feed_disabled"] == 1
    assert stats["status_counts"]["integrated"] == 1
    assert stats["status_counts"]["rejected"] == 1


# ---------------------------------------------------------------------------
# StaticScanner tests
# ---------------------------------------------------------------------------


def test_static_scanner_safe_code(tmp_path: Path) -> None:
    """안전한 코드는 통과한다."""
    safe_file = tmp_path / "safe.py"
    safe_file.write_text("def add(a, b):\n    return a + b\n")
    scanner = StaticScanner()
    result = scanner.scan(safe_file)
    assert result.safe is True
    assert len(result.issues) == 0


def test_static_scanner_dangerous_import(tmp_path: Path) -> None:
    """위험한 import가 탐지된다."""
    unsafe_file = tmp_path / "unsafe.py"
    unsafe_file.write_text("import subprocess\nsubprocess.run(['ls'])\n")
    scanner = StaticScanner()
    result = scanner.scan(unsafe_file)
    assert result.safe is False
    assert len(result.dangerous_imports) > 0
    assert len(result.dangerous_calls) > 0


def test_static_scanner_directory(tmp_path: Path) -> None:
    """디렉토리 전체 스캔이 작동한다."""
    (tmp_path / "safe.py").write_text("x = 1\n")
    (tmp_path / "unsafe.py").write_text("import os\nos.system('x')\n")
    scanner = StaticScanner()
    result = scanner.scan_directory(tmp_path)
    assert result.safe is False
    assert len(result.issues) > 0


# ---------------------------------------------------------------------------
# SandboxExecutor tests
# ---------------------------------------------------------------------------


def test_sandbox_executor_safe_code() -> None:
    """샌드박스에서 안전한 코드가 실행된다."""
    executor = SandboxExecutor()
    result = executor.execute("print(1 + 2)\nx = [1, 2, 3]\nprint(len(x))")
    assert result.success is True
    assert "3" in result.output
    assert result.execution_time_ms > 0


def test_sandbox_executor_syntax_error() -> None:
    """구문 오류는 실패로 반환된다."""
    executor = SandboxExecutor()
    result = executor.execute("def broken(:\n    pass")
    assert result.success is False
    assert "Syntax error" in result.error


def test_sandbox_executor_blocks_dangerous() -> None:
    """위험한 builtins는 차단된다."""
    executor = SandboxExecutor()
    result = executor.execute("open('/etc/passwd')")
    # open이 safe_builtins에 없으므로 NameError 발생
    assert result.success is False


# ---------------------------------------------------------------------------
# ToolAbsorber tests
# ---------------------------------------------------------------------------


def test_tool_absorber_creation(tmp_path: Path) -> None:
    """ToolAbsorber가 생성된다."""
    absorber = create_tool_absorber(tmp_path)
    assert absorber is not None
    assert absorber.auto_feed == DEFAULT_AUTO_FEED  # False
    assert absorber.is_connected() is True


def test_tool_absorber_disconnect_all(tmp_path: Path) -> None:
    """disconnect_all()로 모든 연결을 차단한다."""
    absorber = create_tool_absorber(tmp_path)
    assert absorber.is_connected() is True

    absorber.disconnect_all()
    assert absorber.is_connected() is False

    # 오프라인 상태에서는 도구 발견 불가
    results = absorber.discover_tools("test query")
    assert results == []

    absorber.connect()
    assert absorber.is_connected() is True


def test_tool_absorber_auto_feed_default_false(tmp_path: Path) -> None:
    """auto_feed 기본값은 False (안전 우선)."""
    absorber = create_tool_absorber(tmp_path)
    assert absorber.auto_feed is False
    stats = absorber.get_stats()
    assert stats["auto_feed_default"] is False


def test_tool_absorber_enable_disable_auto_feed(tmp_path: Path) -> None:
    """auto_feed를 수동으로 토글할 수 있다."""
    absorber = create_tool_absorber(tmp_path)

    # 도구 등록 시뮬레이션
    absorber.registry.register(
        ToolRecord(
            tool_id="t1",
            name="Tool 1",
            source_url="https://github.com/o/r",
            source_type="github",
            version="1.0",
            checksum="abc",
            installed_path="/tools/t1",
            status="integrated",
            auto_feed=False,
        )
    )

    assert absorber.get_tool("t1").auto_feed is False
    absorber.enable_auto_feed("t1")
    assert absorber.get_tool("t1").auto_feed is True
    absorber.disable_auto_feed("t1")
    assert absorber.get_tool("t1").auto_feed is False


def test_tool_absorber_get_stats(tmp_path: Path) -> None:
    """흡수기 통계가 반환된다."""
    absorber = create_tool_absorber(tmp_path)
    stats = absorber.get_stats()
    assert "connected" in stats
    assert "auto_feed_default" in stats
    assert "loaded_adapters" in stats
    assert "registry" in stats


def test_tool_absorber_github_status(tmp_path: Path) -> None:
    """GitHub 연결 상태가 반환된다."""
    absorber = create_tool_absorber(tmp_path)
    status = absorber.get_github_status()
    assert "connected" in status
    assert "offline" in status
    assert "api_base" in status


def test_tool_absorber_tool_not_found(tmp_path: Path) -> None:
    """존재하지 않는 도구 실행 시 오류."""
    absorber = create_tool_absorber(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        absorber.execute_tool("nonexistent", "some_func")


def test_create_tool_absorber_factory(tmp_path: Path) -> None:
    """팩토리 함수가 작동한다."""
    absorber = create_tool_absorber(tmp_path)
    assert isinstance(absorber, ToolAbsorber)


# ---------------------------------------------------------------------------
# DownloadManager tests (로컬 파일만, 네트워크 미사용)
# ---------------------------------------------------------------------------


def test_download_manager_dir_checksum(tmp_path: Path) -> None:
    """디렉토리 체크섬이 계산된다."""
    dm = DownloadManager(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hello")
    (sub / "b.txt").write_text("world")
    checksum = dm._dir_checksum(tmp_path)
    assert checksum != ""
    assert len(checksum) == 64  # SHA-256 hex


# ---------------------------------------------------------------------------
# Tool Absorber → External Feedback Loop Integration tests
# ---------------------------------------------------------------------------


def test_tool_absorber_with_feedback_loop(tmp_path: Path) -> None:
    """ToolAbsorber가 ExternalFeedbackLoop와 연동된다."""
    efl = create_external_feedback_loop(state_dir=tmp_path / "efl")
    absorber = create_tool_absorber(
        tmp_path / "absorber",
        external_feedback_loop=efl,
        auto_feed=False,
    )

    stats = absorber.get_stats()
    assert "external_feedback" in stats
    assert stats["external_feedback"]["feedback"]["total_entries"] == 0


def test_tool_absorber_auto_feed_default_false_v2(tmp_path: Path) -> None:
    """ToolAbsorber의 auto_feed 기본값은 False."""
    absorber = create_tool_absorber(tmp_path)
    assert absorber.auto_feed is False
    stats = absorber.get_stats()
    assert stats["auto_feed_default"] is False


def test_tool_absorber_feedback_loop_factory(tmp_path: Path) -> None:
    """create_tool_absorber에 external_feedback_loop를 전달할 수 있다."""
    efl = create_external_feedback_loop(state_dir=tmp_path / "efl")
    absorber = create_tool_absorber(
        tmp_path / "absorber",
        external_feedback_loop=efl,
    )
    assert absorber.external_feedback_loop is efl


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
