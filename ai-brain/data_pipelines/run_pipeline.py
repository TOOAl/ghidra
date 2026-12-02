"""이중 데이터 파이프라인 실행 스크립트.

인간 언어 파이프라인과 컴퓨터 언어 파이프라인을 독립적으로 실행한다.

사용 예시:

  # 인간 언어: 한국어 TOPIK 수집
  python run_pipeline.py human exam --language ko --exam TOPIK --level 2 --year 2024 --raw-file data/topik_raw.json

  # 컴퓨터 언어: 논문 수집
  python run_pipeline.py computer paper --title "Attention Is All You Need" --venue NeurIPS --year 2017 --url https://arxiv.org/abs/1706.03762 --raw-file data/paper_raw.json

  # 통계 조회
  python run_pipeline.py stats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 프로젝트 루트를 PYTHONPATH에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipelines.shared.pipeline_orchestrator import create_orchestrator


def cmd_human_exam(args: argparse.Namespace, orch) -> None:
    """인간 언어 시험 데이터 수집."""
    if not args.raw_file or not Path(args.raw_file).exists():
        print(f"오류: 원시 데이터 파일이 존재하지 않습니다: {args.raw_file}")
        print("먼저 해당 시험의 문제를 수집하여 JSON 파일로 저장하세요.")
        sys.exit(1)

    orch.collect_human_exam(
        language=args.language,
        exam_name=args.exam,
        level=args.level,
        year=args.year,
        raw_file_path=args.raw_file,
    )


def cmd_computer_paper(args: argparse.Namespace, orch) -> None:
    """컴퓨터 언어 논문 데이터 수집."""
    if not args.raw_file or not Path(args.raw_file).exists():
        print(f"오류: 원시 데이터 파일이 존재하지 않습니다: {args.raw_file}")
        print("먼저 해당 논문의 메타데이터를 JSON 파일로 저장하세요.")
        sys.exit(1)

    orch.collect_computer_paper(
        title=args.title,
        authors=args.authors.split(",") if args.authors else [],
        venue=args.venue,
        year=args.year,
        url=args.url,
        raw_file_path=args.raw_file,
        doi=args.doi,
        arxiv_id=args.arxiv_id,
        university=args.university,
        field=args.field,
        abstract=args.abstract,
        key_findings=args.key_findings.split(",") if args.key_findings else [],
        methodology=args.methodology,
        datasets_used=args.datasets.split(",") if args.datasets else [],
        code_available=args.code_available,
        code_url=args.code_url,
        tags=args.tags.split(",") if args.tags else [],
        relevance_score=args.relevance_score,
    )


def cmd_stats(args: argparse.Namespace, orch) -> None:
    """파이프라인 통계 조회."""
    orch.print_stats()


def cmd_list_exams(args: argparse.Namespace, orch) -> None:
    """지원 시험 목록 조회."""
    exams = orch.get_human_supported_exams()
    print("=" * 60)
    print("지원하는 인간 언어 시험 목록")
    print("=" * 60)
    for lang, exam_dict in exams.items():
        print(f"\n[{lang.upper()}]")
        for name, info in exam_dict.items():
            print(f"  {name}: {info['institution']} ({info['country']})")


def cmd_list_venues(args: argparse.Namespace, orch) -> None:
    """지원 학술지 목록 조회."""
    venues = orch.get_computer_supported_venues()
    universities = orch.get_computer_top_universities()
    print("=" * 60)
    print("지원하는 컴퓨터 언어 학술지 및 대학 목록")
    print("=" * 60)
    print("\n[주요 학술지]")
    for v in venues:
        print(f"  {v}")
    print("\n[최고 대학 연구 기관]")
    for u in universities:
        print(f"  {u}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="이중 데이터 파이프라인 (인간 언어 / 컴퓨터 언어)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # human exam
    human_exam = subparsers.add_parser("human", help="인간 언어 파이프라인")
    human_sub = human_exam.add_subparsers(dest="subcommand", required=True)

    exam_p = human_sub.add_parser("exam", help="언어 시험 데이터 수집")
    exam_p.add_argument("--language", required=True, help="언어 코드 (ko, en, zh, ja, ru)")
    exam_p.add_argument("--exam", required=True, help="시험명 (TOPIK, SAT, HSK, JLPT, TORFL 등)")
    exam_p.add_argument("--level", required=True, help="난이도")
    exam_p.add_argument("--year", type=int, required=True, help="연도")
    exam_p.add_argument("--raw-file", required=True, help="수집된 원시 데이터 JSON 파일 경로")
    exam_p.set_defaults(func=cmd_human_exam)

    # computer paper
    computer_paper = subparsers.add_parser("computer", help="컴퓨터 언어 파이프라인")
    computer_sub = computer_paper.add_subparsers(dest="subcommand", required=True)

    paper_p = computer_sub.add_parser("paper", help="학술 논문 데이터 수집")
    paper_p.add_argument("--title", required=True, help="논문 제목")
    paper_p.add_argument("--authors", required=True, help="저자 (콤마 구분)")
    paper_p.add_argument("--venue", required=True, help="게재지 (ACL, EMNLP, NeurIPS 등)")
    paper_p.add_argument("--year", type=int, required=True, help="연도")
    paper_p.add_argument("--url", required=True, help="논문 URL")
    paper_p.add_argument("--raw-file", required=True, help="수집된 원시 데이터 JSON 파일 경로")
    paper_p.add_argument("--doi", help="DOI")
    paper_p.add_argument("--arxiv-id", help="arXiv ID")
    paper_p.add_argument("--university", help="소속 대학")
    paper_p.add_argument("--field", help="연구 분야")
    paper_p.add_argument("--abstract", help="초록")
    paper_p.add_argument("--key-findings", help="핵심 발견사항 (콤마 구분)")
    paper_p.add_argument("--methodology", help="방법론")
    paper_p.add_argument("--datasets", help="사용 데이터셋 (콤마 구분)")
    paper_p.add_argument("--code-available", action="store_true", help="코드 공개 여부")
    paper_p.add_argument("--code-url", help="코드 URL")
    paper_p.add_argument("--tags", help="태그 (콤마 구분)")
    paper_p.add_argument("--relevance-score", type=float, help="관련성 점수 (0-1)")
    paper_p.set_defaults(func=cmd_computer_paper)

    # stats
    stats_p = subparsers.add_parser("stats", help="파이프라인 통계 조회")
    stats_p.set_defaults(func=cmd_stats)

    # list exams
    list_exams = subparsers.add_parser("list-exams", help="지원 시험 목록 조회")
    list_exams.set_defaults(func=cmd_list_exams)

    # list venues
    list_venues = subparsers.add_parser("list-venues", help="지원 학술지 목록 조회")
    list_venues.set_defaults(func=cmd_list_venues)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    orch = create_orchestrator()
    args.func(args, orch)


if __name__ == "__main__":
    main()