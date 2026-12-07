#!/usr/bin/env python3
"""
.sbrain 포맷 도구 테스트
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from scripts.sbrain_tool import (
    HEADER_SIZE,
    MAGIC,
    SbrainError,
    read_sbrain,
    validate_sbrain,
    write_sbrain,
)

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_metadata() -> dict:
    return {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 1000,
        "quant_method": "block_symmetric_int4",
        "ability": "test",
        "level": 1,
        "tier": 1,
    }


@pytest.fixture
def sample_weights() -> bytes:
    # 32개 가중치 (1개 블록) INT4 니블 패킹: 스케일(4) + 니블(16) = 20 바이트
    scale = struct.pack("<f", 1.0)
    nibbles = bytes([0x12, 0x34, 0x56, 0x78] * 4)  # 16 바이트
    return scale + nibbles


# ---------------------------------------------------------------------------
# write_sbrain / read_sbrain 왕복 테스트
# ---------------------------------------------------------------------------


def test_write_and_read_roundtrip(
    tmp_path: Path, sample_metadata: dict, sample_weights: bytes
) -> None:
    """쓰기 후 읽기로 데이터가 일치하는지 확인한다."""
    out_path = tmp_path / "test.sbrain"
    write_sbrain(out_path, sample_metadata, sample_weights)

    meta, weights = read_sbrain(out_path)
    assert meta == sample_metadata
    assert weights == sample_weights


def test_write_creates_valid_header(
    tmp_path: Path, sample_metadata: dict, sample_weights: bytes
) -> None:
    """작성된 파일의 헤더가 사양에 부합하는지 확인한다."""
    out_path = tmp_path / "header_test.sbrain"
    write_sbrain(out_path, sample_metadata, sample_weights)

    data = out_path.read_bytes()
    assert data[:4] == MAGIC
    assert data[4] == 1  # version
    meta_len = int.from_bytes(data[5:8], "little")
    assert meta_len == len(json.dumps(sample_metadata, ensure_ascii=False).encode("utf-8"))
    assert data[12:HEADER_SIZE] == b"\x00" * 9  # reserved


def test_read_existing_sbrain_files() -> None:
    """기존 .sbrain 파일들이 모두 읽히는지 확인한다."""
    models_dir = Path("models")
    sbrain_files = sorted(models_dir.glob("*.sbrain"))
    assert len(sbrain_files) > 0, "models/에 .sbrain 파일이 없습니다"

    for path in sbrain_files:
        meta, weights = read_sbrain(path)
        assert "format" in meta
        assert "bits" in meta
        assert "block_size" in meta
        assert "created_at" in meta
        assert len(weights) > 0


# ---------------------------------------------------------------------------
# validate_sbrain 테스트
# ---------------------------------------------------------------------------


def test_validate_valid_file(
    tmp_path: Path, sample_metadata: dict, sample_weights: bytes
) -> None:
    """유효한 파일의 검증 결과가 valid=True이어야 한다."""
    out_path = tmp_path / "valid.sbrain"
    write_sbrain(out_path, sample_metadata, sample_weights)

    result = validate_sbrain(out_path)
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["metadata"] == sample_metadata


def test_validate_nonexistent_file() -> None:
    """존재하지 않는 파일은 valid=False여야 한다."""
    result = validate_sbrain(Path("/nonexistent/file.sbrain"))
    assert result["valid"] is False
    assert "존재하지 않습니다" in result["errors"][0]


def test_validate_truncated_file(tmp_path: Path) -> None:
    """잘린 파일은 valid=False여야 한다."""
    bad_path = tmp_path / "truncated.sbrain"
    bad_path.write_bytes(b"SBRN\x01\x00\x00\x00")  # 헤더만 있고 데이터 없음
    result = validate_sbrain(bad_path)
    assert result["valid"] is False


def test_validate_bad_magic(tmp_path: Path) -> None:
    """잘못된 매직 바이트는 valid=False여야 한다."""
    bad_path = tmp_path / "bad_magic.sbrain"
    bad_path.write_bytes(b"XXXX\x01\x00\x00\x00" + b"\x00" * 20)
    result = validate_sbrain(bad_path)
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# write_sbrain 필수 필드 검증 테스트
# ---------------------------------------------------------------------------


def test_write_missing_required_fields(
    tmp_path: Path, sample_weights: bytes
) -> None:
    """필수 필드가 누락되면 SbrainError가 발생해야 한다."""
    out_path = tmp_path / "incomplete.sbrain"
    incomplete_meta = {"format": "SynapseBrain-v1"}  # 필수 필드 대부분 누락
    with pytest.raises(SbrainError):
        write_sbrain(out_path, incomplete_meta, sample_weights)


# ---------------------------------------------------------------------------
# CLI 통합 테스트
# ---------------------------------------------------------------------------


def test_cli_info(tmp_path: Path, sample_metadata: dict, sample_weights: bytes) -> None:
    """CLI info 명령이 작동하는지 확인한다."""
    import argparse

    from scripts.sbrain_tool import cmd_info

    out_path = tmp_path / "cli_test.sbrain"
    write_sbrain(out_path, sample_metadata, sample_weights)

    args = argparse.Namespace(file=out_path)
    exit_code = cmd_info(args)
    assert exit_code == 0


def test_cli_validate(tmp_path: Path, sample_metadata: dict, sample_weights: bytes) -> None:
    """CLI validate 명령이 작동하는지 확인한다."""
    import argparse

    from scripts.sbrain_tool import cmd_validate

    out_path = tmp_path / "cli_validate.sbrain"
    write_sbrain(out_path, sample_metadata, sample_weights)

    args = argparse.Namespace(file=out_path)
    exit_code = cmd_validate(args)
    assert exit_code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
