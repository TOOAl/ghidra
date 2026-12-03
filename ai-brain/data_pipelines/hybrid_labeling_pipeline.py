"""
하이브리드 라벨링 파이프라인 (Hybrid Labeling Pipeline)

"인간이 전략을 수립하고 AI가 빠른 추론을 수행하는" 하이브리드 접근법을
7개 변수 자동 라벨링에 적용합니다.

구조:
1. 인간 전략 설정 (Human Strategy Config): 변수별 우선순위, 임계값, 인간 검토 필요 여부
2. AI 실행 (LLM Teacher): 인간 전략에 따라 자동 라벨링 수행
3. Self-Consistency 필터: 다중 실행 결과 일치 여부 검증
4. 인간 검토 큐: 신뢰도가 낮거나 인간 검토가 필요한 항목 인간 검토용으로 분리
5. 최종 데이터셋: 검증된 고품질 라벨 데이터

실행 방법:
    python hybrid_labeling_pipeline.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.shared.human_strategy_config import (
    HumanStrategyConfig,
    VariableStrategy,
    create_default_strategy,
    validate_strategy,
    strategy_to_dict,
)
from data_pipelines.shared.llm_teacher_prompt import (
    PromptGenerator,
    PromptConfig,
    SelfConsistencyFilter,
    ConsistencyResult,
)
from brain_engine.curriculum_learning import VARIABLE_TYPES
from brain_engine.objective_evaluation import (
    ObjectiveEvaluator,
    EvaluationResult,
)

# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class LabelingTask:
    """라벨링 작업 단위."""
    item_id: str
    text: str
    language: str
    priority: int = 1  # 전략에서 정의한 변수 우선순위 기반


@dataclass
class AILabelingResult:
    """AI가 수행한 라벨링 결과."""
    item_id: str
    text: str
    language: str
    annotation: dict  # {변수명: {value, type, confidence, reason}}
    strategy_used: dict  # 사용된 전략 정보
    consistency_passed: bool
    consistency_ratio: float
    needs_human_review: bool
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class HumanReviewItem:
    """인간 검토가 필요한 항목."""
    item_id: str
    text: str
    ai_annotation: dict
    review_reason: str  # 'low_confidence', 'priority_variable', 'consistency_failed'
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class PipelineResult:
    """파이프라인 전체 결과."""
    total_tasks: int = 0
    ai_labeled: int = 0
    consistency_passed: int = 0
    consistency_failed: int = 0
    human_review_needed: int = 0
    human_review_completed: int = 0
    final_dataset: list = field(default_factory=list)
    evaluation_result: Optional[EvaluationResult] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ---------------------------------------------------------------------------
# 하이브리드 라벨링 파이프라인
# ---------------------------------------------------------------------------


class HybridLabelingPipeline:
    """
    인간 전략 + AI 실행 하이브리드 라벨링 파이프라인.

    1. 인간이 수립한 전략(변수별 우선순위, 임계값 등)을 기반으로
    2. AI(LLM Teacher)가 자동 라벨링을 수행하고
    3. Self-Consistency 필터로 검증한 후
    4. 인간 검토가 필요한 항목을 분리하여
    5. 최종 고품질 데이터셋을 생성합니다.
    """

    def __init__(self, strategy: Optional[HumanStrategyConfig] = None) -> None:
        self.strategy = strategy or create_default_strategy(language="ko")

        # 전략 검증
        errors = validate_strategy(self.strategy)
        if errors:
            raise ValueError(f"전략 설정 오류: {errors}")

        # LLM Teacher 프롬프트 생성기 (전략 기반)
        prompt_config = PromptConfig(
            language=self.strategy.language,
            num_few_shot=self.strategy.num_consistency_runs,
            use_chain_of_thought=self.strategy.use_chain_of_thought,
            use_self_consistency=True,
            num_consistency_runs=self.strategy.num_consistency_runs,
            consistency_threshold=self.strategy.consistency_threshold,
        )
        self.prompt_generator = PromptGenerator(config=prompt_config)

        # Self-Consistency 필터
        self.consistency_filter = SelfConsistencyFilter(
            threshold=self.strategy.consistency_threshold,
        )

        # 객관적 평가기
        self.evaluator = ObjectiveEvaluator(
            confidence_threshold=self.strategy.global_confidence_threshold,
        )

    def run(
        self,
        tasks: list[LabelingTask],
        ai_label_func,  # (system_prompt, user_prompt, num_runs) -> list[dict]
    ) -> PipelineResult:
        """
        하이브리드 라벨링 파이프라인 실행.

        Args:
            tasks: 라벨링할 작업 리스트
            ai_label_func: AI 라벨링 함수 (프롬프트 -> 여러 실행 결과)

        Returns:
            PipelineResult
        """
        result = PipelineResult()
        result.total_tasks = len(tasks)

        # 1단계: AI 자동 라벨링 + Self-Consistency 검증
        ai_results: list[AILabelingResult] = []
        human_review_queue: list[HumanReviewItem] = []

        for task in tasks:
            # 프롬프트 생성 (전략 반영)
            system_prompt = self.prompt_generator.generate_system_prompt(task.language)
            user_prompt = self.prompt_generator.generate_user_prompt(
                task.text,
                task.language,
            )

            # AI 다중 실행 (Self-Consistency용)
            ai_executions = ai_label_func(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                num_runs=self.strategy.num_consistency_runs,
            )

            # Self-Consistency 필터링
            consistency_result = self.consistency_filter.filter(ai_executions)

            # AI 라벨링 결과 구성
            ai_result = AILabelingResult(
                item_id=task.item_id,
                text=task.text,
                language=task.language,
                annotation=consistency_result.final_annotation if consistency_result else {},
                strategy_used=strategy_to_dict(self.strategy),
                consistency_passed=consistency_result.passed if consistency_result else False,
                consistency_ratio=consistency_result.consensus_ratio if consistency_result else 0.0,
                needs_human_review=False,
            )

            # 인간 검토 필요 여부 판단
            needs_review = False
            review_reason = ""

            # 1. Self-Consistency 실패
            if not ai_result.consistency_passed:
                needs_review = True
                review_reason = "consistency_failed"

            # 2. 우선순위 변수의 신뢰도가 낮음
            elif not needs_review:
                for vt in VARIABLE_TYPES:
                    var_strategy = self.strategy.get_variable_strategy(vt)
                    if var_strategy and var_strategy.require_human_review:
                        va = ai_result.annotation.get(vt, {})
                        conf = va.get("confidence")
                        numeric_conf = self._confidence_to_numeric(conf)
                        if numeric_conf is not None and numeric_conf < var_strategy.confidence_threshold:
                            needs_review = True
                            review_reason = "low_confidence_priority_variable"
                            break

            # 3. 전체 신뢰도가 글로벌 임계값 미만
            if not needs_review:
                avg_conf = self._compute_avg_confidence(ai_result.annotation)
                if avg_conf < self.strategy.global_confidence_threshold:
                    needs_review = True
                    review_reason = "low_global_confidence"

            ai_result.needs_human_review = needs_review

            if needs_review:
                human_review_queue.append(
                    HumanReviewItem(
                        item_id=task.item_id,
                        text=task.text,
                        ai_annotation=ai_result.annotation,
                        review_reason=review_reason,
                    )
                )

            ai_results.append(ai_result)
            result.ai_labeled += 1

            if ai_result.consistency_passed:
                result.consistency_passed += 1
            else:
                result.consistency_failed += 1

        result.human_review_needed = len(human_review_queue)

        # 2단계: 인간 검토 큐 분리 (실제 인간 검토는 외부에서 수행)
        # 여기서는 검토 필요 항목을 기록만 하고, 실제 검토는 사용자가 수행

        # 3단계: 최종 데이터셋 구성 (Self-Consistency 통과 + 인간 검토 완료 항목)
        for ai_result in ai_results:
            if ai_result.consistency_passed and not ai_result.needs_human_review:
                result.final_dataset.append({
                    "item_id": ai_result.item_id,
                    "text": ai_result.text,
                    "language": ai_result.language,
                    "variables": ai_result.annotation,
                    "source": "ai_auto",
                    "confidence_passed": True,
                })

        print(f"파이프라인 실행 완료:")
        print(f"  - 총 작업: {result.total_tasks}")
        print(f"  - AI 라벨링: {result.ai_labeled}")
        print(f"  - Self-Consistency 통과: {result.consistency_passed}")
        print(f"  - Self-Consistency 실패: {result.consistency_failed}")
        print(f"  - 인간 검토 필요: {result.human_review_needed}")
        print(f"  - 최종 데이터셋: {len(result.final_dataset)}")

        return result

    def evaluate_final_dataset(
        self,
        ground_truths: list[dict],
    ) -> EvaluationResult:
        """
        최종 데이터셋을 객관적 평가합니다.
        """
        # final_dataset을 predictions 형식으로 변환
        predictions = []
        for item in self._last_result.final_dataset:
            predictions.append({
                "item_id": item["item_id"],
                "variables": item["variables"],
            })

        result = self.evaluator.evaluate(predictions, ground_truths)
        self.evaluator.print_report(result)
        return result

    @staticmethod
    def _confidence_to_numeric(conf: object) -> Optional[float]:
        """신뢰도 값(문자열 또는 숫자)을 0.0~1.0 사이의 float로 변환합니다."""
        if conf is None:
            return None
        if isinstance(conf, (int, float)):
            return float(conf)
        if isinstance(conf, str):
            mapping = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3, "NONE": 0.0}
            return mapping.get(conf.upper(), 0.5)
        return None

    def _compute_avg_confidence(self, annotation: dict) -> float:
        """어노테이션의 평균 신뢰도를 계산합니다."""
        confidences = []
        for vt in VARIABLE_TYPES:
            va = annotation.get(vt, {})
            conf = va.get("confidence")
            numeric_conf = self._confidence_to_numeric(conf)
            if numeric_conf is not None:
                confidences.append(numeric_conf)
        if confidences:
            return sum(confidences) / len(confidences)
        return 0.0

    def get_human_review_queue(self) -> list[HumanReviewItem]:
        """인간 검토 대기열을 반환합니다."""
        # 실제 구현에서는 DB나 파일에서 로드
        return []

    def export_dataset(
        self,
        result: PipelineResult,
        output_path: str | Path,
    ) -> None:
        """
        최종 데이터셋을 JSONL 파일로 내보냅니다.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for item in result.final_dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"데이터셋 내보내기 완료: {output_path} ({len(result.final_dataset)} 항목)")


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_pipeline(
    language: str = "ko",
    strategy: Optional[HumanStrategyConfig] = None,
) -> HybridLabelingPipeline:
    """하이브리드 라벨링 파이프라인을 생성합니다."""
    if strategy is None:
        strategy = create_default_strategy(language=language)
    return HybridLabelingPipeline(strategy=strategy)


def create_sample_tasks(
    count: int = 10,
    language: str = "ko",
) -> list[LabelingTask]:
    """테스트용 샘플 작업을 생성합니다."""
    sample_texts = [
        "어제 지민이가 학교에서 숙제를 했어.",
        "소방관이 불타는 집에서 아이를 구했다.",
        "민수가 버스를 타고 도서관에 갔다.",
        "엄마가 시장에서 과일을 샀다.",
        "선생님이 교실에서 수업을 설명했다.",
        "친구가 공원에서 축구를 했다.",
        "아버지가 회사에서 회의를 했다.",
        "동생이 방에서 책을 읽었다.",
        "이웃이 아파트에서 자동차를 주차했다.",
        "손님이 식당에서 음식을 주문했다.",
    ]

    tasks = []
    for i in range(min(count, len(sample_texts))):
        tasks.append(LabelingTask(
            item_id=f"sample_{i+1:03d}",
            text=sample_texts[i],
            language=language,
        ))
    return tasks


if __name__ == "__main__":
    # 테스트: 더미 AI 라벨링 함수로 파이프라인 실행
    print("=" * 60)
    print("하이브리드 라벨링 파이프라인 테스트")
    print("=" * 60)

    # 전략 생성
    strategy = create_default_strategy(language="ko")

    # 파이프라인 생성
    pipeline = create_pipeline(language="ko", strategy=strategy)

    # 샘플 작업 생성
    tasks = create_sample_tasks(count=5, language="ko")

    # 더미 AI 라벨링 함수 (실제로는 LLM API 호출)
    def dummy_ai_label_func(system_prompt, user_prompt, num_runs):
        """더미 AI 실행 (실제 구현 시 LLM API로 대체)"""
        executions = []
        for run in range(num_runs):
            executions.append({
                "item_id": "dummy",
                "text": "dummy",
                "language": "ko",
                "annotation": {
                    "시간": {"value": "어제", "type": "extractive", "confidence": "HIGH", "reason": "명시적 표현"},
                    "장소": {"value": "학교에서", "type": "extractive", "confidence": "HIGH", "reason": "명시적 표현"},
                    "행위자": {"value": "지민이가", "type": "extractive", "confidence": "HIGH", "reason": "명시적 표현"},
                    "목적": {"value": "숙제를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "추론"},
                    "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "없음"},
                    "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "없음"},
                    "결과": {"value": "숙제를 함", "type": "abstractive", "confidence": "MEDIUM", "reason": "추론"},
                },
            })
        return executions

    # 파이프라인 실행
    result = pipeline.run(tasks, dummy_ai_label_func)

    print()
    print("✅ 하이브리드 라벨링 파이프라인 테스트 완료!")
