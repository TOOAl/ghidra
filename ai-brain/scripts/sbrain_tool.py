#!/usr/bin/env python3
"""
SynapseBrain (.sbrain) 포맷 도구

.sbrain 파일의 읽기, 쓰기, 검증, 마이그레이션을 수행한다.
순수 Python 표준 라이브러리만 사용한다.

사용 예:
    # .sbrain 파일 정보 표시
    python scripts/sbrain_tool.py info models/core_ability_coding_int4.sbrain

    # .sbrain 파일 검증
    python scripts/sbrain_tool.py validate models/core_ability_coding_int4.sbrain

    # 기존 .sbrain 파일을 Format v1로 마이그레이션
    python scripts/sbrain_tool.py migrate models/core_ability_coding_int4.sbrain models/migrated.sbrain

    # 메타데이터와 가중치로 .sbrain 파일 생성
    python scripts/sbrain_tool.py create --meta metadata.json --weights weights.bin output.sbrain
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

MAGIC: bytes = b"SBRN"
VERSION: int = 1
HEADER_SIZE: int = 21  # 4(Magic) + 1(Version) + 3(MetaLen) + 4(WeightLen) + 9(Reserved)
RESERVED_SIZE: int = 9

REQUIRED_META_FIELDS: list[str] = [
    "format",
    "version",
    "bits",
    "block_size",
    "created_at",
    "total_params",
    "quant_method",
]


# ---------------------------------------------------------------------------
# 예외
# ---------------------------------------------------------------------------


class SbrainError(Exception):
    """SynapseBrain 포맷 관련 예외."""


# ---------------------------------------------------------------------------
# 읽기 / 쓰기
# ---------------------------------------------------------------------------


def read_sbrain(path: Path) -> tuple[dict[str, Any], bytes]:
    """.sbrain 파일을 읽어 (메타데이터 딕셔너리, 가중치 바이트)를 반환한다.

    Args:
        path: .sbrain 파일 경로

    Returns:
        (메타데이터 딕셔너리, 가중치 바이트)

    Raises:
        SbrainError: 파일이 손상되었거나 포맷이 유효하지 않은 경우
        FileNotFoundError: 파일이 존재하지 않는 경우
    """
    if not path.exists():
        raise FileNotFoundError(f"파일이 존재하지 않습니다: {path}")

    data: bytes = path.read_bytes()

    if len(data) < HEADER_SIZE:
        raise SbrainError(
            f"파일이 너무 짧습니다: {len(data)} 바이트 (최소 {HEADER_SIZE} 바이트 필요)"
        )

    # Magic 바이트 검증
    magic: bytes = data[:4]
    if magic != MAGIC:
        raise SbrainError(f"잘못된 매직 바이트: {magic!r} (예상: {MAGIC!r})")

    # 버전 읽기 (기존 v4 파일도 읽을 수 있도록 허용)
    version: int = data[4]
    if version not in (1, 4):
        raise SbrainError(
            f"지원하지 않는 포맷 버전: {version} (지원 버전: 1, 4)"
        )

    # 메타데이터 길이 (uint24_LE)
    meta_len: int = int.from_bytes(data[5:8], "little")

    # 예약 필드 검증 (v1 파일은 모두 0이어야 함, v4 파일은 기존 데이터 포함 가능)
    reserved: bytes = data[12:HEADER_SIZE]
    if version == 1 and reserved != b"\x00" * RESERVED_SIZE:
        raise SbrainError(
            f"예약 필드가 0이 아닙니다: {reserved.hex()}"
        )

    # 오프셋 계산
    meta_start: int = HEADER_SIZE
    meta_end: int = meta_start + meta_len

    # v1: 가중치 길이는 헤더에 명시 (bytes 8-11, uint32_LE)
    # v4: 가중치 길이는 파일 끝까지 (헤드에 명시된 길이와 다를 수 있음)
    weight_len: int = (
        int.from_bytes(data[8:12], "little")
        if version == 1
        else len(data) - meta_end
    )

    weight_start: int = meta_end
    weight_end: int = weight_start + weight_len

    if len(data) < weight_end:
        raise SbrainError(
            f"파일이 손상되었습니다: "
            f"예상 크기 {weight_end} 바이트, 실제 {len(data)} 바이트"
        )

    # 메타데이터 JSON 파싱
    try:
        metadata: dict[str, Any] = json.loads(
            data[meta_start:meta_end].decode("utf-8")
        )
    except json.JSONDecodeError as exc:
        raise SbrainError(f"메타데이터 JSON 파싱 실패: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SbrainError(f"메타데이터 UTF-8 디코딩 실패: {exc}") from exc

    # 가중치 데이터 추출
    weights: bytes = data[weight_start:weight_end]

    return metadata, weights


def write_sbrain(
    path: Path,
    metadata: dict[str, Any],
    weight_bytes: bytes,
) -> None:
    """.sbrain 파일을 작성한다.

    Args:
        path: 출력 파일 경로
        metadata: 메타데이터 딕셔너리
        weight_bytes: 가중치 이진 데이터

    Raises:
        SbrainError: 메타데이터에 필수 필드가 누락된 경우
    """
    # 필수 메타 필드 검증
    missing: list[str] = [
        f for f in REQUIRED_META_FIELDS if f not in metadata
    ]
    if missing:
        raise SbrainError(
            f"필수 메타데이터 필드가 누락됨: {', '.join(missing)}"
        )

    meta_bytes: bytes = json.dumps(
        metadata, ensure_ascii=False
    ).encode("utf-8")
    meta_len: int = len(meta_bytes)
    weight_len: int = len(weight_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<B", VERSION))
        f.write(struct.pack("<I", meta_len)[:3])  # uint24_LE
        f.write(struct.pack("<I", weight_len))
        f.write(b"\x00" * RESERVED_SIZE)
        f.write(meta_bytes)
        f.write(weight_bytes)


# ---------------------------------------------------------------------------
# 검증
# ---------------------------------------------------------------------------


def validate_sbrain(path: Path) -> dict[str, Any]:
    """.sbrain 파일을 검증하고 검증 결과를 반환한다.

    Args:
        path: .sbrain 파일 경로

    Returns:
        검증 결과 딕셔너리
            {
                "valid": bool,
                "errors": list[str],
                "warnings": list[str],
                "metadata": dict | None,
                "file_size": int,
                "meta_len": int,
                "weight_len": int,
            }
    """
    result: dict[str, Any] = {
        "valid": False,
        "errors": [],
        "warnings": [],
        "metadata": None,
        "file_size": 0,
        "meta_len": 0,
        "weight_len": 0,
    }

    if not path.exists():
        result["errors"].append(f"파일이 존재하지 않습니다: {path}")
        return result

    data: bytes = path.read_bytes()
    result["file_size"] = len(data)

    if len(data) < HEADER_SIZE:
        result["errors"].append(
            f"파일이 너무 짧습니다: {len(data)} 바이트 (최소 {HEADER_SIZE} 바이트 필요)"
        )
        return result

    # Magic
    magic: bytes = data[:4]
    if magic != MAGIC:
        result["errors"].append(
            f"잘못된 매직 바이트: {magic!r} (예상: {MAGIC!r})"
        )
        return result

    # Version (기존 v4 파일도 읽을 수 있도록 허용)
    version: int = data[4]
    if version not in (1, 4):
        result["errors"].append(
            f"지원하지 않는 포맷 버전: {version} (지원 버전: 1, 4)"
        )
        return result

    # MetaLen
    meta_len: int = int.from_bytes(data[5:8], "little")
    result["meta_len"] = meta_len

    # Reserved (v1 파일은 모두 0이어야 함, v4 파일은 기존 데이터 포함 가능)
    reserved: bytes = data[12:HEADER_SIZE]
    if version == 1 and reserved != b"\x00" * RESERVED_SIZE:
        result["warnings"].append(
            f"예약 필드가 0이 아닙니다: {reserved.hex()}"
        )

    # v1: 가중치 길이는 헤더에 명시 (bytes 8-11, uint32_LE)
    # v4: 가중치 길이는 파일 끝까지 (헤드에 명시된 길이와 다를 수 있음)
    weight_len: int = (
        int.from_bytes(data[8:12], "little")
        if version == 1
        else len(data) - HEADER_SIZE - meta_len
    )
    result["weight_len"] = weight_len

    # 전체 크기 검증
    expected_size: int = HEADER_SIZE + meta_len + weight_len
    if len(data) < expected_size:
        result["errors"].append(
            f"파일이 손상되었습니다: "
            f"예상 크기 {expected_size} 바이트, 실제 {len(data)} 바이트"
        )
        return result
    elif len(data) > expected_size:
        result["warnings"].append(
            f"파일에 여분 데이터가 있습니다: "
            f"{len(data) - expected_size} 바이트"
        )

    # 메타데이터 파싱
    try:
        metadata: dict[str, Any] = json.loads(
            data[HEADER_SIZE:HEADER_SIZE + meta_len].decode("utf-8")
        )
        result["metadata"] = metadata
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        result["errors"].append(f"메타데이터 파싱 실패: {exc}")
        return result

    # 필수 메타 필드 검증 (버전별 필수 필드 다름)
    if version == 1:
        required_fields: list[str] = REQUIRED_META_FIELDS
    else:
        # v4: 포맷, 비트, 블록 크기, 생성 시각은 필수
        required_fields = ["format", "bits", "block_size", "created_at"]
    missing: list[str] = [
        f for f in required_fields if f not in metadata
    ]
    if missing:
        result["errors"].append(
            f"필수 메타데이터 필드 누락: {', '.join(missing)}"
        )

    # bits 값 검증
    bits: int = metadata.get("bits", 0)
    if bits not in (4, 8):
        result["warnings"].append(
            f"비트 수가 4 또는 8이 아닙니다: {bits}"
        )

    # valid 플래그
    result["valid"] = len(result["errors"]) == 0

    return result


# ---------------------------------------------------------------------------
# 마이그레이션 (기존 .sbrain → Format v1)
# ---------------------------------------------------------------------------


def migrate_sbrain(src_path: Path, dst_path: Path) -> None:
    """.sbrain 파일을 Format v1으로 마이그레이션한다.

    기존 관롱적 포맷(v4)의 헤더 구조를 Format v1 표준 헤더로 변환한다.
    메타데이터 JSON과 가중치 데이터는 보존된다.

    Args:
        src_path: 소스 .sbrain 파일 경로
        dst_path: 대상 .sbrain 파일 경로

    Raises:
        SbrainError: 소스 파일을 읽을 수 없거나 포맷을 알 수 없는 경우
    """
    if not src_path.exists():
        raise FileNotFoundError(f"소스 파일이 존재하지 않습니다: {src_path}")

    data: bytes = src_path.read_bytes()

    if len(data) < 8:
        raise SbrainError(f"파일이 너무 짧아 마이그레이션할 수 없습니다: {len(data)} 바이트")

    magic: bytes = data[:4]
    if magic != MAGIC:
        raise SbrainError(f"잘못된 매직 바이트: {magic!r}")

    # 기존 포맷에서 메타데이터 길이 읽기 (uint24_LE, 오프셋 5-7)
    meta_len: int = int.from_bytes(data[5:8], "little")

    # JSON 메타데이터 추출 (오프셋 21부터 시작하는 기존 관례)
    # 기존 파일은 헤더가 21 바이트였으므로 JSON 시작 오프셋은 21
    legacy_meta_start: int = 21
    if len(data) < legacy_meta_start + meta_len:
        raise SbrainError(
            f"메타데이터 영역을 읽을 수 없습니다: "
            f"필요 {legacy_meta_start + meta_len} 바이트, 실제 {len(data)} 바이트"
        )

    meta_bytes: bytes = data[legacy_meta_start:legacy_meta_start + meta_len]
    weight_bytes: bytes = data[legacy_meta_start + meta_len:]

    # 메타데이터 파싱 (버전 정보 업데이트용)
    try:
        metadata: dict[str, Any] = json.loads(meta_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SbrainError(f"기존 메타데이터 JSON 파싱 실패: {exc}") from exc

    # 버전을 Format v1로 업데이트
    metadata["version"] = VERSION
    if "format" not in metadata:
        metadata["format"] = "SynapseBrain-v1"

    # v1 필수 필드 기본값 채우기
    if "total_params" not in metadata:
        # 가중치 바이트 수에서 파라미터 수 추정 (INT4: 20바이트당 32개 가중치)
        bits = metadata.get("bits", 4)
        weight_bytes_len: int = len(weight_bytes)
        if bits == 4:
            # INT4: 블록당 20바이트(스케일4 + 니블16)로 32개 가중치
            estimated_params = weight_bytes_len * 32 // 20
        else:
            # INT8: 블록당 36바이트(스케일4 + int8 32)로 32개 가중치
            estimated_params = weight_bytes_len * 32 // 36
        metadata["total_params"] = estimated_params

    if "quant_method" not in metadata:
        bits = metadata.get("bits", 4)
        metadata["quant_method"] = (
            "block_symmetric_int4" if bits == 4 else "block_symmetric_int8"
        )

    # Format v1로 작성
    write_sbrain(dst_path, metadata, weight_bytes)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SynapseBrain (.sbrain) 포맷 도구"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # info
    info_p = subparsers.add_parser("info", help=".sbrain 파일 정보 표시")
    info_p.add_argument("file", type=Path, help=".sbrain 파일 경로")

    # validate
    val_p = subparsers.add_parser("validate", help=".sbrain 파일 검증")
    val_p.add_argument("file", type=Path, help=".sbrain 파일 경로")

    # migrate
    mig_p = subparsers.add_parser("migrate", help="기존 .sbrain 파일을 Format v1로 마이그레이션")
    mig_p.add_argument("src", type=Path, help="소스 .sbrain 파일 경로")
    mig_p.add_argument("dst", type=Path, help="대상 .sbrain 파일 경로")

    # create
    cre_p = subparsers.add_parser("create", help="메타데이터와 가중치로 .sbrain 파일 생성")
    cre_p.add_argument("--meta", type=Path, required=True, help="메타데이터 JSON 파일 경로")
    cre_p.add_argument("--weights", type=Path, required=True, help="가중치 이진 파일 경로")
    cre_p.add_argument("output", type=Path, help="출력 .sbrain 파일 경로")

    return parser


def cmd_info(args: argparse.Namespace) -> int:
    try:
        metadata, weights = read_sbrain(args.file)
    except (FileNotFoundError, SbrainError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print(f"파일: {args.file}")
    print(f"포맷: {metadata.get('format', 'N/A')}")
    print(f"버전: {metadata.get('version', 'N/A')}")
    print(f"양자화 비트: {metadata.get('bits', 'N/A')}")
    print(f"블록 크기: {metadata.get('block_size', 'N/A')}")
    print(f"양자화 방법: {metadata.get('quant_method', 'N/A')}")
    print(f"전체 파라미터: {metadata.get('total_params', 'N/A')}")
    print(f"생성 시각: {metadata.get('created_at', 'N/A')}")
    print(f"가중치 크기: {len(weights)} 바이트")

    # 선택 필드 출력
    for key in ("ability", "level", "tier", "skill_id", "specimen_id", "entry_fn",
                "vocab_size", "hidden_dim", "sandbox_pass_rate"):
        if key in metadata:
            print(f"{key}: {metadata[key]}")

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    result = validate_sbrain(args.file)

    print(f"파일: {args.file}")
    print(f"파일 크기: {result['file_size']} 바이트")
    print(f"메타데이터 길이: {result['meta_len']} 바이트")
    print(f"가중치 길이: {result['weight_len']} 바이트")

    if result["valid"]:
        print("상태: ✅ 유효")
    else:
        print("상태: ❌ 무효")

    if result["errors"]:
        print("\n오류:")
        for err in result["errors"]:
            print(f"  - {err}")

    if result["warnings"]:
        print("\n경고:")
        for warn in result["warnings"]:
            print(f"  - {warn}")

    if result["metadata"]:
        print("\n메타데이터:")
        print(json.dumps(result["metadata"], ensure_ascii=False, indent=2))

    return 0 if result["valid"] else 1


def cmd_migrate(args: argparse.Namespace) -> int:
    try:
        migrate_sbrain(args.src, args.dst)
    except (FileNotFoundError, SbrainError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print(f"마이그레이션 완료: {args.src} → {args.dst}")
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    try:
        meta_bytes: bytes = args.meta.read_bytes()
        metadata: dict[str, Any] = json.loads(meta_bytes.decode("utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"오류: 메타데이터 파일을 읽을 수 없습니다: {exc}", file=sys.stderr)
        return 1

    try:
        weight_bytes: bytes = args.weights.read_bytes()
    except FileNotFoundError as exc:
        print(f"오류: 가중치 파일을 읽을 수 없습니다: {exc}", file=sys.stderr)
        return 1

    try:
        write_sbrain(args.output, metadata, weight_bytes)
    except SbrainError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print(f"생성 완료: {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return cmd_info(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "migrate":
        return cmd_migrate(args)
    if args.command == "create":
        return cmd_create(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "read_sbrain",
    "write_sbrain",
    "validate_sbrain",
    "migrate_sbrain",
    "MAGIC",
    "VERSION",
    "HEADER_SIZE",
    "SbrainError",
]