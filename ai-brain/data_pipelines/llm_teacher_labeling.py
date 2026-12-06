"""
LLM Teacher 자동 라벨링 모듈 (LLM Teacher Auto-Labeling)

인간이 수립한 7개 변수 주석 가이드라인을 바탕으로,
LLM(Teacher)이 자동 라벨링을 수행합니다.

지원 모드:
1. 로컬 시뮬레이션 모드: 인터넷 없이도 테스트 가능 (더미 라벨링)
2. 외부 LLM API 모드: OpenAI, Anthropic, 로컬 LLM 서버 연동 가능
3. Self-Consistency 필터링: 다중 실행 결과 일치 여부 검증

실행 방법:
    python llm_teacher_labeling.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.shared.human_strategy_config import (
    HumanStrategyConfig,
    create_default_strategy,
    validate_strategy,
    VARIABLE_TYPES,
)
from data_pipelines.shared.llm_teacher_prompt import (
    PromptGenerator,
    PromptConfig,
    SelfConsistencyFilter,
    ConsistencyResult,
)
from data_pipelines.hybrid_labeling_pipeline import LabelingTask


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class LabelingConfig:
    """라벨링 설정."""
    language: str = "ko"
    num_consistency_runs: int = 3
    consistency_threshold: float = 0.67
    use_chain_of_thought: bool = True
    confidence_threshold: float = 0.7
    mode: str = "local_simulation"  # 'local_simulation', 'external_api'
    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    model_name: Optional[str] = None


@dataclass
class LabelingResult:
    """단일 항목 라벨링 결과."""
    item_id: str
    text: str
    language: str
    annotation: dict
    consistency_passed: bool
    consistency_ratio: float
    confidence_score: float
    needs_human_review: bool
    source: str = "llm_teacher"
    labeled_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "language": self.language,
            "variables": self.annotation,
            "consistency_passed": self.consistency_passed,
            "consistency_ratio": self.consistency_ratio,
            "confidence_score": self.confidence_score,
            "needs_human_review": self.needs_human_review,
            "source": self.source,
            "labeled_at": self.labeled_at,
        }


# ---------------------------------------------------------------------------
# LLM Teacher 라벨러
# ---------------------------------------------------------------------------


class LLMTeacherLabeler:
    """
    LLM Teacher 기반 자동 라벨러.

    인간 전략(변수별 우선순위, 임계값 등)에 따라 LLM이 자동 라벨링을 수행하고,
    Self-Consistency 필터로 고품질 결과를 선별합니다.
    """

    def __init__(self, config: Optional[LabelingConfig] = None) -> None:
        self.config = config or LabelingConfig()

        # 전략 검증
        self.strategy = create_default_strategy(language=self.config.language)
        errors = validate_strategy(self.strategy)
        if errors:
            raise ValueError(f"전략 설정 오류: {errors}")

        # 프롬프트 생성기
        self.prompt_generator = PromptGenerator(
            config=PromptConfig(
                language=self.config.language,
                num_few_shot=2,
                use_chain_of_thought=self.config.use_chain_of_thought,
                use_self_consistency=True,
                num_consistency_runs=self.config.num_consistency_runs,
                consistency_threshold=self.config.consistency_threshold,
            )
        )

        # Self-Consistency 필터
        self.consistency_filter = SelfConsistencyFilter(
            threshold=self.config.consistency_threshold,
        )

        # 라벨링 통계
        self.stats = {
            "total": 0,
            "consistency_passed": 0,
            "consistency_failed": 0,
            "human_review_needed": 0,
            "high_confidence": 0,
        }

    def label(
        self,
        text: str,
        item_id: str,
        ai_label_func: Optional[Callable] = None,
    ) -> LabelingResult:
        """
        단일 텍스트를 라벨링합니다.

        Args:
            text: 라벨링할 텍스트
            item_id: 항목 ID
            ai_label_func: AI 라벨링 함수 (기본값: 로컬 시뮬레이션)

        Returns:
            LabelingResult
        """
        self.stats["total"] += 1

        # 프롬프트 생성
        system_prompt = self.prompt_generator.generate_system_prompt(self.config.language)
        user_prompt = self.prompt_generator.generate_user_prompt(
            text,
            self.config.language,
        )

        # AI 실행 (기본값: 로컬 시뮬레이션)
        if ai_label_func is None:
            ai_label_func = self._local_simulation_label

        ai_executions = ai_label_func(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_runs=self.config.num_consistency_runs,
        )

        # Self-Consistency 필터링
        consistency_result = self.consistency_filter.filter(ai_executions)

        if consistency_result is None:
            # 필터링 실패 시 기본값
            annotation = {}
            consistency_passed = False
            consistency_ratio = 0.0
        else:
            annotation = consistency_result.final_annotation
            consistency_passed = consistency_result.passed
            consistency_ratio = consistency_result.consensus_ratio

        # 신뢰도 점수 계산
        confidence_score = self._compute_confidence(annotation)

        # 인간 검토 필요 여부
        needs_human_review = self._needs_human_review(
            annotation, consistency_passed, confidence_score
        )

        # 통계 업데이트
        if consistency_passed:
            self.stats["consistency_passed"] += 1
        else:
            self.stats["consistency_failed"] += 1

        if needs_human_review:
            self.stats["human_review_needed"] += 1

        if confidence_score >= self.config.confidence_threshold:
            self.stats["high_confidence"] += 1

        return LabelingResult(
            item_id=item_id,
            text=text,
            language=self.config.language,
            annotation=annotation,
            consistency_passed=consistency_passed,
            consistency_ratio=consistency_ratio,
            confidence_score=confidence_score,
            needs_human_review=needs_human_review,
        )

    def label_batch(
        self,
        texts: list[dict],
        ai_label_func: Optional[Callable] = None,
    ) -> list[LabelingResult]:
        """
        여러 텍스트를 배치 라벨링합니다.

        Args:
            texts: [{"item_id": "...", "text": "..."}, ...]
            ai_label_func: AI 라벨링 함수

        Returns:
            LabelingResult 리스트
        """
        results = []
        for item in texts:
            result = self.label(
                text=item["text"],
                item_id=item.get("item_id", f"item_{len(results)}"),
                ai_label_func=ai_label_func,
            )
            results.append(result)
        return results

    def _local_simulation_label(
        self,
        system_prompt: str,
        user_prompt: str,
        num_runs: int,
    ) -> list[dict]:
        """
        로컬 시뮬레이션 라벨링 (인터넷 불필요).

        실제 구현 시에는 외부 LLM API로 대체하십시오.
        텍스트 해시 기반으로 결정론적 결과를 생성하여 Self-Consistency 테스트가 가능합니다.
        실행 간 일관성을 높이기 위해, 기본 라벨은 고정하고 신뢰도만 약간 변동시킵니다.
        """
        import hashlib
        import random

        # 텍스트 해시 기반 시드 (동일 텍스트는 동일한 결과)
        text_hash = hashlib.md5(user_prompt.encode("utf-8")).hexdigest()
        seed = int(text_hash[:8], 16)
        base_rng = random.Random(seed)

        # 기본 라벨 생성 (모든 실행에서 동일)
        base_annotation = {}
        for vt in VARIABLE_TYPES:
            if base_rng.random() > 0.3:  # 70% 확률로 값 할당
                base_annotation[vt] = {
                    "value": f"extracted_{vt}",
                    "type": base_rng.choice(["extractive", "abstractive"]),
                    "confidence": "HIGH",
                    "reason": "기본 라벨",
                }
            else:
                base_annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "언급되지 않음",
                }

        # 실행마다 약간의 변형만 (실제 LLM의 미묘한 차이 시뮬레이션)
        executions = []
        for run in range(num_runs):
            run_rng = random.Random(seed + run * 1000)
            annotation = {}
            for vt, base_va in base_annotation.items():
                if base_va["value"] is None:
                    # not_mentioned는 그대로 유지
                    annotation[vt] = dict(base_va)
                else:
                    # 값은 동일, 신뢰도만 약간 변동
                    conf_options = ["HIGH", "MEDIUM", "LOW"]
                    # 80% 확률로 동일 confidence, 20%로 인접 단계
                    if run_rng.random() < 0.8:
                        conf = base_va["confidence"]
                    else:
                        conf_idx = conf_options.index(base_va["confidence"])
                        conf = conf_options[max(0, min(2, conf_idx + run_rng.choice([-1, 1])))]

                    annotation[vt] = {
                        "value": base_va["value"],
                        "type": base_va["type"],
                        "confidence": conf,
                        "reason": f"시뮬레이션 라벨링 (실행 {run + 1})",
                    }
            executions.append({
                "item_id": "sim",
                "text": "sim",
                "language": self.config.language,
                "annotation": annotation,
            })
        return executions

    def _compute_confidence(self, annotation: dict) -> float:
        """어노테이션의 평균 신뢰도를 계산합니다."""
        confidences = []
        for vt in VARIABLE_TYPES:
            va = annotation.get(vt, {})
            conf = va.get("confidence")
            if conf is not None:
                mapping = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
                confidences.append(mapping.get(conf, 0.5))
        if confidences:
            return sum(confidences) / len(confidences)
        return 0.0

    def _needs_human_review(
        self,
        annotation: dict,
        consistency_passed: bool,
        confidence_score: float,
    ) -> bool:
        """인간 검토 필요 여부를 판단합니다."""
        # Self-Consistency 실패
        if not consistency_passed:
            return True

        # 전체 신뢰도 낮음
        if confidence_score < self.config.confidence_threshold:
            return True

        # 우선순위 변수의 신뢰도가 낮음
        for vt in VARIABLE_TYPES:
            var_strategy = self.strategy.get_variable_strategy(vt)
            if var_strategy and var_strategy.require_human_review:
                va = annotation.get(vt, {})
                conf = va.get("confidence")
                if conf is not None:
                    mapping = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
                    numeric_conf = mapping.get(conf, 0.5)
                    if numeric_conf < var_strategy.confidence_threshold:
                        return True

        return False

    def get_stats(self) -> dict:
        """라벨링 통계를 반환합니다."""
        return self.stats.copy()


# ---------------------------------------------------------------------------
# 외부 LLM API 연동 (예시)
# ---------------------------------------------------------------------------


class ExternalLLMLabeler:
    """
    외부 LLM API 연동 라벨러.

    OpenAI, Anthropic, 로컬 LLM 서버 등 외부 모델을 사용할 때 연동합니다.
    """

    def __init__(
        self,
        api_endpoint: str,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4",
    ) -> None:
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model_name = model_name

    def label(
        self,
        system_prompt: str,
        user_prompt: str,
        num_runs: int = 3,
    ) -> list[dict]:
        """
        외부 LLM API를 호출하여 라벨링합니다.

        실제 구현 시에는 requests 또는 httpx를 사용하여 API를 호출하십시오.
        """
        raise NotImplementedError(
            "외부 LLM API 연동은 실제 구현이 필요합니다. "
            "요청 형식에 맞춰 system_prompt와 user_prompt를 전송하고, "
            "JSON 응답을 파싱하여 반환하십시오."
        )


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_labeler(
    language: str = "ko",
    num_consistency_runs: int = 3,
    consistency_threshold: float = 0.67,
    mode: str = "local_simulation",
) -> LLMTeacherLabeler:
    """LLM Teacher 라벨러를 생성합니다."""
    config = LabelingConfig(
        language=language,
        num_consistency_runs=num_consistency_runs,
        consistency_threshold=consistency_threshold,
        mode=mode,
    )
    return LLMTeacherLabeler(config=config)


def save_labeling_results(
    results: list[LabelingResult],
    file_path: Path,
) -> None:
    """라벨링 결과를 JSONL 파일로 저장합니다."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    print(f"라벨링 결과 저장 완료: {file_path} ({len(results)} 항목)")


if __name__ == "__main__":
    # 테스트
    print("=" * 60)
    print("LLM Teacher 자동 라벨링 모듈 테스트")
    print("=" * 60)

    labeler = create_labeler(language="ko")

    test_texts = [
        {"item_id": "test_001", "text": "어제 지민이가 학교에서 숙제를 했어."},
        {"item_id": "test_002", "text": "소방관이 불타는 집에서 아이를 구했다."},
        {"item_id": "test_003", "text": "민수가 버스를 타고 도서관에 갔다."},
    ]

    results = labeler.label_batch(test_texts)

    for r in results:
        print(f"\n[{r.item_id}] {r.text[:40]}...")
        print(f"  Self-Consistency 통과: {r.consistency_passed} (비율: {r.consistency_ratio:.2f})")
        print(f"  신뢰도 점수: {r.confidence_score:.2f}")
        print(f"  인간 검토 필요: {r.needs_human_review}")
        for vt in VARIABLE_TYPES:
            va = r.annotation.get(vt, {})
            val = va.get("value")
            conf = va.get("confidence")
            if val is not None:
                print(f"  {vt}: {val} (신뢰도: {conf})")

    print("\n" + "=" * 60)
    print("통계:")
    print(labeler.get_stats())
    print("=" * 60)
    print("✅ LLM Teacher 자동 라벨링 모듈 테스트 완료!")
