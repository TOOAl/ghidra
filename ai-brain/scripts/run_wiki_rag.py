#!/usr/bin/env python3
"""
Wiki RAG CLI 도구 — 로컬 위키 지식베이스 검색 및 .sbrain 추론 연동

외장하드 안에서 자라나는 양자화 AI 두뇌(.sbrain)에
vault/10_Wiki/ 위키 지식을 의미 기반으로 연동한다.

서버 불필요, 외부 API 호출 없음, 순수 Python + CPU-only.

사용 예:
    # 위키 검색 (의미 기반)
    python scripts/run_wiki_rag.py \
        --vault ai-brain/vault \
        --state ai-brain/state \
        --query "양자화 모델 크기 줄이는 방법" \
        --top-k 3

    # .sbrain 추론에 위키 컨텍스트 주입
    python scripts/run_wiki_rag.py \
        --vault ai-brain/vault \
        --state ai-brain/state \
        --model models/core_ability_coding_int4.sbrain \
        --query "오늘 날씨가 좋네요" \
        --task sentiment \
        --with-wiki

    # 지식베이스 통계
    python scripts/run_wiki_rag.py \
        --vault ai-brain/vault \
        --state ai-brain/state \
        --stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.wiki_rag import (  # noqa: E402
    DEFAULT_CONTEXT_CHARS,
    DEFAULT_TOP_K,
    WikiRAG,
    create_wiki_rag,
)
from scripts.run_sbrain_inference import (  # noqa: E402
    LocalInferenceEngine,
    format_result,
)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:

    parser = argparse.ArgumentParser(
        description="Wiki RAG CLI 도구 — 로컬 위키 지식베이스 검색 및 .sbrain 추론 연동"
    )
    parser.add_argument(
        "--vault",
        type=Path,
        default=Path("ai-brain/vault"),
        help="vault 루트 디렉토리 (기본: ai-brain/vault)",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("ai-brain/state"),
        help="상태 파일 디렉토리 (기본: ai-brain/state)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="검색할 질문 텍스트",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"반환할 최대 노트 수 (기본: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_CONTEXT_CHARS,
        help=f"컨텍스트 최대 문자 수 (기본: {DEFAULT_CONTEXT_CHARS})",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="지식베이스 통계 출력",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON 형식으로 출력",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=".sbrain 모델 파일 경로 (--with-wiki 시 필수)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="추론할 입력 텍스트",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["sentiment", "nli", "entity", "all"],
        help="추론 태스크 (기본: all)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="ko",
        choices=["ko", "en", "zh", "ja", "ru"],
        help="언어 코드 (기본: ko)",
    )
    parser.add_argument(
        "--premise",
        type=str,
        default=None,
        help="NLI 전제 문장",
    )
    parser.add_argument(
        "--hypothesis",
        type=str,
        default=None,
        help="NLI 가설 문장",
    )
    parser.add_argument(
        "--with-wiki",
        action="store_true",
        help="추론에 위키 컨텍스트를 주입한다",
    )
    return parser


def cmd_stats(rag: WikiRAG, json_output: bool = False) -> int:
    """지식베이스 통계를 출력한다."""
    stats = rag.get_stats()
    if json_output:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print("Wiki RAG 지식베이스 통계")
        print("=" * 60)
        print(f"vault 디렉토리: {stats['vault_dir']}")
        print(f"위키 디렉토리: {stats['wiki_dir']}")
        print(f"총 노트 수: {stats['total_notes']}")
        print(f"총 단어 수: {stats['total_words']}")
        print(f"의미 인덱스 로드: {stats['semantic_loaded']}")
        print("")
        print("카테고리별 분포:")
        for cat, count in sorted(stats["categories"].items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}개")
        print("=" * 60)
    return 0


def cmd_search(rag: WikiRAG, query: str, top_k: int, max_chars: int, json_output: bool = False) -> int:
    """위키 검색을 수행한다."""
    results = rag.retrieve(query, top_k=top_k)

    if json_output:
        output = {
            "query": query,
            "top_k": top_k,
            "results_count": len(results),
            "results": [
                {
                    "title": r["title"],
                    "category": r["category"],
                    "final_score": r["final_score"],
                    "similarity_score": r["similarity_score"],
                    "matched_keywords": r.get("matched_keywords", []),
                    "summary": r.get("summary", ""),
                    "path": r["path"],
                }
                for r in results
            ],
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print(f"Wiki 검색: '{query}'")
        print("=" * 60)
        if not results:
            print("관련 위키 지식을 찾을 수 없습니다.")
        else:
            print(rag.format_context(results, max_chars=max_chars))
    return 0


def cmd_infer_with_wiki(
    rag: WikiRAG,
    model_path: Path,
    input_text: str,
    task: str,
    lang: str,
    premise: str | None,
    hypothesis: str | None,
    top_k: int,
    max_chars: int,
    json_output: bool = False,
) -> int:
    """위키 컨텍스트를 주입하여 .sbrain 추론을 수행한다."""
    # .sbrain 추론 엔진 초기화
    try:
        engine = LocalInferenceEngine(model_path=model_path, lang=lang)
    except (FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    # 위키 컨텍스트 검색
    wiki_results = rag.retrieve(input_text, top_k=top_k)
    wiki_context = rag.format_context(wiki_results, max_chars=max_chars)

    # 추론 수행
    try:
        if task == "sentiment":
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "sentiment": engine.infer_sentiment(input_text),
            }
        elif task == "nli":
            p = premise or input_text
            h = hypothesis or input_text
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "nli": engine.infer_nli(p, h),
            }
        elif task == "entity":
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "entity": engine.infer_entity(input_text),
            }
        else:
            result = engine.infer_all(
                text=input_text,
                premise=premise,
                hypothesis=hypothesis,
            )
    except Exception as exc:
        print(f"추론 중 오류 발생: {exc}", file=sys.stderr)
        return 1

    # 위키 컨텍스트를 결과에 추가
    result["wiki_context"] = wiki_context
    result["wiki_results_count"] = len(wiki_results)

    if json_output:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_result(result, verbose=True))
        print("")
        print("[위키 컨텍스트 주입됨]")
        print(wiki_context)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        rag = create_wiki_rag(vault_dir=args.vault, state_dir=args.state)
    except Exception as exc:
        print(f"오류: WikiRAG 초기화 실패: {exc}", file=sys.stderr)
        return 1

    if args.stats:
        return cmd_stats(rag, json_output=args.json)

    if args.query:
        return cmd_search(rag, args.query, args.top_k, args.max_chars, json_output=args.json)

    if args.with_wiki:
        if not args.model:
            print("오류: --with-wiki 사용 시 --model이 필요합니다.", file=sys.stderr)
            return 1
        if not args.input:
            print("오류: --with-wiki 사용 시 --input이 필요합니다.", file=sys.stderr)
            return 1
        return cmd_infer_with_wiki(
            rag=rag,
            model_path=args.model,
            input_text=args.input,
            task=args.task,
            lang=args.lang,
            premise=args.premise,
            hypothesis=args.hypothesis,
            top_k=args.top_k,
            max_chars=args.max_chars,
            json_output=args.json,
        )

    # 기본: 도움말 출력
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "cmd_stats",
    "cmd_search",
    "cmd_infer_with_wiki",
    "main",
]