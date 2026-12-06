"""Phase 1 실행 스크립트.

데이터 파이프라인 + 스키마 정식화 (가장 병목이 되는 부분).

사용 예시:

  # 샘플 골든셋 생성 및 통계 확인
  python ai-brain/data_pipelines/run_phase1.py init-sample

  # 골든셋 통계 조회
  python ai-brain/data_pipelines/run_phase1.py stats --file <골든셋_JSONL_경로>

  # 주석 가이드라인 확인
  python ai-brain/data_pipelines/run_phase1.py guidelines
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 프로젝트 루트를 PYTHONPATH에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipelines.shared.phase1_golden_set import (
    create_golden_set_manager,
    create_sample_golden_set,
)


def cmd_init_sample(args: argparse.Namespace) -> None:
    """테스트용 샘플 골든셋을 생성한다."""
    output_dir = Path(args.output_dir) if args.output_dir else Path(
        "ai-brain/data_pipelines/human_language/processed/golden_set_sample"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manager = create_golden_set_manager(str(output_dir))
    create_sample_golden_set(manager, num_items_per_lang=args.num_per_lang)

    output_file = output_dir / "golden_set_sample.jsonl"
    manager.save_to_jsonl(str(output_file))

    print(f"\n샘플 골든셋 저장: {output_file}")
    manager.print_stats()


def cmd_stats(args: argparse.Namespace) -> None:
    """골든셋 통계를 조회한다."""
    if not args.file or not Path(args.file).exists():
        print(f"오류: 파일이 존재하지 않습니다: {args.file}")
        sys.exit(1)

    from data_pipelines.shared.phase1_golden_set import GoldenSetManager

    manager = GoldenSetManager(str(Path(args.file).parent))
    count = manager.load_from_jsonl(args.file)
    print(f"로드된 항목: {count}개")
    manager.print_stats()


def cmd_guidelines(args: argparse.Namespace) -> None:
    """주석 가이드라인을 출력한다."""
    guidelines_path = (
        Path(PROJECT_ROOT)
        / "ai-brain"
        / "data_pipelines"
        / "human_language"
        / "annotation_guidelines.md"
    )
    if not guidelines_path.exists():
        print(f"오류: 가이드라인 파일을 찾을 수 없습니다: {guidelines_path}")
        sys.exit(1)

    with open(guidelines_path, "r", encoding="utf-8") as f:
        print(f.read())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1: 데이터 파이프라인 + 스키마 정식화"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # init-sample
    init_sample = subparsers.add_parser(
        "init-sample", help="테스트용 샘플 골든셋 생성"
    )
    init_sample.add_argument(
        "--output-dir",
        help="출력 디렉토리 (기본: human_language/processed/golden_set_sample)",
    )
    init_sample.add_argument(
        "--num-per-lang",
        type=int,
        default=5,
        help="언어당 샘플 개수 (기본: 5)",
    )
    init_sample.set_defaults(func=cmd_init_sample)

    # stats
    stats = subparsers.add_parser("stats", help="골든셋 통계 조회")
    stats.add_argument("--file", required=True, help="골든셋 JSONL 파일 경로")
    stats.set_defaults(func=cmd_stats)

    # guidelines
    guidelines = subparsers.add_parser("guidelines", help="주석 가이드라인 출력")
    guidelines.set_defaults(func=cmd_guidelines)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()