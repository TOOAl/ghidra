#!/usr/bin/env python3
"""
온라인 학습 + 피드백 루프 CLI 도구

추론 결과에 대한 사용자 피드백을 수집·저장하고,
임계치 도달 시 의미 기억(SemanticMemory) 재학습을 트리거한다.

외장하드 안에서 자라나는 양자화 AI 두뇌(.sbrain)에
사용자 피드백을 연동하는 온라인 학습 루프이다.

서버 불필요, 외부 API 호출 없음, 순수 Python + CPU-only.

사용 예:
    # 피드백 제출
    python scripts/run_feedback_loop.py \
        --state ai-brain/state \
        --submit \
        --input "오늘 날씨가 좋네요" \
        --task sentiment \
        --prediction '{"label": "positive", "confidence": 0.85}' \
        --feedback correct \
        --confidence 0.85

    # 피드백 통계 조회
    python scripts/run_feedback_loop.py \
        --state ai-brain/state \
        --stats

    # 온라인 학습 트리거 상태 확인
    python scripts/run_feedback_loop.py \
        --state ai-brain/state \
        --trigger-status

    # 온라인 학습 강제 실행
    python scripts/run_feedback_loop.py \
        --state ai-brain/state \
        --trigger \
        --vault ai-brain/vault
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

from brain_engine.feedback_loop import (  # noqa: E402
    DEFAULT_FEEDBACK_THRESHOLD,
    FeedbackCollector,
    FeedbackStore,
    OnlineLearningTrigger,
    create_feedback_pipeline,
)
from brain_engine.semantic_memory import SemanticMemory  # noqa: E402

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:
    parser = argparse.ArgumentParser(
        description="온라인 학습 + 피드백 루프 CLI 도구"
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("ai-brain/state"),
        help="상태 파일 디렉토리 (기본: ai-brain/state)",
    )
    parser.add_argument(
        "--vault",
        type=Path,
        default=Path("ai-brain/vault"),
        help="vault 루트 디렉토리 (기본: ai-brain/vault)",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="피드백 제출 모드",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="추론 입력 텍스트",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["sentiment", "nli", "entity", "all"],
        help="추론 태스크 (기본: all)",
    )
    parser.add_argument(
        "--prediction",
        type=str,
        default=None,
        help="모델 예측 결과 (JSON 문자열)",
    )
    parser.add_argument(
        "--feedback",
        type=str,
        default=None,
        choices=["correct", "incorrect", "corrected"],
        help="사용자 피드백 (correct/incorrect/corrected)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.0,
        help="모델 신뢰도 (0.0 ~ 1.0)",
    )
    parser.add_argument(
        "--corrected-result",
        type=str,
        default=None,
        help="수정된 정답 (JSON 문자열, feedback=corrected 시)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="피드백 통계 출력",
    )
    parser.add_argument(
        "--trigger-status",
        action="store_true",
        help="학습 트리거 상태 확인",
    )
    parser.add_argument(
        "--trigger",
        action="store_true",
        help="온라인 학습 강제 실행",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_FEEDBACK_THRESHOLD,
        help=f"피드백 누적 임계치 (기본: {DEFAULT_FEEDBACK_THRESHOLD})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON 형식으로 출력",
    )
    return parser


def cmd_submit(args: Any, collector: FeedbackCollector) -> int:
    """피드백을 제출한다."""
    if not args.input:
        print("오류: --input이 필요합니다.", file=sys.stderr)
        return 1
    if not args.feedback:
        print("오류: --feedback이 필요합니다.", file=sys.stderr)
        return 1

    # prediction 파싱
    prediction: dict[str, Any] = {}
    if args.prediction:
        try:
            prediction = json.loads(args.prediction)
        except json.JSONDecodeError as exc:
            print(f"오류: --prediction JSON 파싱 실패: {exc}", file=sys.stderr)
            return 1

    # corrected_result 파싱
    corrected_result: dict[str, Any] | None = None
    if args.corrected_result:
        try:
            corrected_result = json.loads(args.corrected_result)
        except json.JSONDecodeError as exc:
            print(f"오류: --corrected-result JSON 파싱 실패: {exc}", file=sys.stderr)
            return 1

    record = collector.submit(
        input_text=args.input,
        task=args.task,
        prediction=prediction,
        user_feedback=args.feedback,
        confidence=args.confidence,
        corrected_result=corrected_result,
        context={"source": "cli"},
    )

    if args.json:
        print(json.dumps(record.to_dict(), ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print("피드백 제출 완료")
        print("=" * 60)
        print(f"입력: {record.input_text}")
        print(f"태스크: {record.task}")
        print(f"피드백: {record.user_feedback}")
        print(f"신뢰도: {record.confidence}")
        print(f"보상: {record.reward()}")
        print(f"시간: {record.timestamp}")
        print("=" * 60)
    return 0


def cmd_stats(store: FeedbackStore, json_output: bool = False) -> int:
    """피드백 통계를 출력한다."""
    stats = store.get_stats()
    if json_output:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print("피드백 통계")
        print("=" * 60)
        print(f"총 피드백 수: {stats['total']}")
        print(f"  - correct: {stats['correct']}")
        print(f"  - incorrect: {stats['incorrect']}")
        print(f"  - corrected: {stats['corrected']}")
        print(f"긍정 비율: {stats['positive_rate']}")
        print(f"평균 신뢰도: {stats['avg_confidence']}")
        print("")
        print("태스크별 분포:")
        for task, count in sorted(stats["tasks"].items(), key=lambda x: -x[1]):
            print(f"  {task}: {count}개")
        print("=" * 60)
    return 0


def cmd_trigger_status(trigger: OnlineLearningTrigger, json_output: bool = False) -> int:
    """학습 트리거 상태를 출력한다."""
    status = trigger.get_trigger_status()
    if json_output:
        print(json.dumps(status, ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print("온라인 학습 트리거 상태")
        print("=" * 60)
        print(f"총 피드백 수: {status['total_feedback']}")
        print(f"마지막 트리거 시점 개수: {status['last_trigger_count']}")
        print(f"마지막 트리거 이후 신규 피드백: {status['new_feedback_since_last_trigger']}")
        print(f"임계치: {status['threshold']}")
        print(f"최소 재학습 피드백: {status['min_feedback_for_retrain']}")
        print(f"트리거 필요: {status['should_trigger']}")
        print(f"이유: {status['reason']}")
        print("=" * 60)
    return 0


def cmd_trigger(
    trigger: OnlineLearningTrigger,
    vault_dir: Path,
    json_output: bool = False,
) -> int:
    """온라인 학습을 실행한다."""
    # SemanticMemory 초기화 (state/semantic.json 로드 보장)
    state_dir = trigger.store.state_dir
    _ = SemanticMemory(state_dir=state_dir)

    # Vault에서 위키 노트 로드 (재학습용 데이터)
    notes: list[dict[str, Any]] = []
    wiki_dir = vault_dir / "10_Wiki"
    if wiki_dir.exists():
        for md_file in sorted(wiki_dir.glob("*.md")):
            try:
                text = md_file.read_text(encoding="utf-8")
            except Exception:
                continue
            # 간단한 노트 파싱
            title = md_file.stem
            notes.append(
                {
                    "slug": title,
                    "title": title,
                    "body": text,
                    "category": "wiki",
                    "tags": [],
                }
            )

    # 부정적 피드백 조회
    negative_feedback = trigger.store.get_negative_feedback(limit=50)

    result = trigger.trigger_retrain(
        notes=notes,
        negative_feedback=negative_feedback,
    )

    if json_output:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("=" * 60)
        print("온라인 학습 실행 결과")
        print("=" * 60)
        print(f"실행 시각: {result['triggered_at']}")
        print(f"총 피드백: {result['total_feedback']}")
        print(f"긍정 비율: {result['positive_rate']}")
        print(f"의미 기억 재학습: {result['semantic_retrained']}")
        print(f"신경망 재학습 권고: {result['neural_retrain_recommended']}")
        if result.get("semantic_stats"):
            print(f"의미 기억 통계: {result['semantic_stats']}")
        if result.get("negative_feedback_learned"):
            print(f"부정적 피드백 학습 반영: {result['negative_feedback_learned']}건")
        print(f"메시지: {result['message']}")
        print("=" * 60)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        store, collector, trigger = create_feedback_pipeline(
            state_dir=args.state,
        )
        trigger.threshold = args.threshold
    except Exception as exc:
        print(f"오류: 피드백 파이프라인 초기화 실패: {exc}", file=sys.stderr)
        return 1

    if args.submit:
        return cmd_submit(args, collector)

    if args.stats:
        return cmd_stats(store, json_output=args.json)

    if args.trigger_status:
        return cmd_trigger_status(trigger, json_output=args.json)

    if args.trigger:
        return cmd_trigger(trigger, args.vault, json_output=args.json)

    # 기본: 도움말 출력
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "cmd_submit",
    "cmd_stats",
    "cmd_trigger_status",
    "cmd_trigger",
    "main",
]
