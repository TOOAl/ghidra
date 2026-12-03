"""
인간 전략 설정 모듈 (Human Strategy Configuration)

"인간이 전략을 수립하고 AI가 빠른 추론을 수행하는" 하이브리드 접근법에서
인간이 정의하는 전략(전략적 방향, 우선순위, 임계값 등)을 설정합니다.

실행 방법:
    python human_strategy_config.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.curriculum_learning import VARIABLE_TYPES


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class VariableStrategy:
    """
    단일 변수의 전략 설정.

    인간이 각 변수에 대해 어떤 가중치를 두고, 어떤 신뢰도 기준을 적용할지 결정합니다.
    """

    variable_type: str
    priority: int  # 1=최우선, 7=최우선 아님
    confidence_threshold: float  # 이 변수에 적용할 최소 신뢰도 (0.0~1.0)
    extraction_type_preference: str  # 'extractive' or 'abstractive' or 'both'
    require_human_review: bool  # AI가 라벨링한 결과에 대해 인간 검토 필요 여부
    max_abstractive_inference: bool  # 추상적 명제 유추 허용 여부


@dataclass
class HumanStrategyConfig:
    """
    전체 인간 전략 설정.

    LLM Teacher가 자동 라벨링을 수행할 때 따를 전략적 가이드라인을 정의합니다.
    """

    # 전체 설정
    project_name: str
    language: str  # 'ko', 'en', 'zh', 'ja', 'ru'
    version: str = "1.0"

    # 변수별 전략
    variable_strategies: dict[str, VariableStrategy] = field(default_factory=dict)

    # 전체 신뢰도 임계값 (기본값)
    global_confidence_threshold: float = 0.7

    # Self-Consistency 설정
    num_consistency_runs: int = 3
    consistency_threshold: float = 0.67

    # 추론 모드
    use_chain_of_thought: bool = True
    max_abstractive_inference: bool = True

    # 인간 검토 비율 (전체 데이터 중 인간이 직접 검토할 비율)
    human_review_ratio: float = 0.1  # 10%

    created_at: str = field(default_factory=lambda: __import__("datetime").datetime.now().isoformat())

    def get_variable_strategy(self, variable_type: str) -> Optional[VariableStrategy]:
        """특정 변수의 전략을 반환합니다."""
        return self.variable_strategies.get(variable_type)

    def get_confidence_threshold(self, variable_type: str) -> float:
        """특정 변수의 신뢰도 임계값을 반환합니다."""
        strategy = self.get_variable_strategy(variable_type)
        if strategy:
            return strategy.confidence_threshold
        return self.global_confidence_threshold

    def requires_human_review(self, variable_type: str) -> bool:
        """해당 변수에 대해 인간 검토가 필요한지 반환합니다."""
        strategy = self.get_variable_strategy(variable_type)
        if strategy:
            return strategy.require_human_review
        return False


# ---------------------------------------------------------------------------
# 기본 전략 템플릿 (인간이 수립하는 7개 변수 전략)
# ---------------------------------------------------------------------------


def create_default_strategy(
    language: str = "ko",
) -> HumanStrategyConfig:
    """
    기본 인간 전략을 생성합니다.

    인간의 직관과 도메인 지식을 반영하여 각 변수에 우선순위와 임계값을 설정합니다.
    """

    strategies = {
        "시간": VariableStrategy(
            variable_type="시간",
            priority=1,  # 가장 중요: 사건의 시점을 먼저 파악
            confidence_threshold=0.8,  # 높은 신뢰도 요구 (명시적 표현이 많음)
            extraction_type_preference="extractive",  # 표면 추출형 우선
            require_human_review=False,
            max_abstractive_inference=False,
        ),
        "장소": VariableStrategy(
            variable_type="장소",
            priority=2,
            confidence_threshold=0.8,
            extraction_type_preference="extractive",
            require_human_review=False,
            max_abstractive_inference=False,
        ),
        "행위자": VariableStrategy(
            variable_type="행위자",
            priority=3,  # 중요: 누가 행동을 수행했는지
            confidence_threshold=0.85,  # 매우 높은 신뢰도 요구
            extraction_type_preference="extractive",
            require_human_review=True,  # 오류 시 치명적이므로 인간 검토
            max_abstractive_inference=False,
        ),
        "결과": VariableStrategy(
            variable_type="결과",
            priority=4,
            confidence_threshold=0.75,
            extraction_type_preference="abstractive",
            require_human_review=True,
            max_abstractive_inference=True,
        ),
        "목적": VariableStrategy(
            variable_type="목적",
            priority=5,  # 중간 중요도: 원문에 명시되지 않을 수 있음
            confidence_threshold=0.6,  # 상대적으로 낮은 임계값 (추론 필요)
            extraction_type_preference="abstractive",  # 추상적 명제 유추 우선
            require_human_review=True,  # 추론이므로 인간 검토 필요
            max_abstractive_inference=True,
        ),
        "수단": VariableStrategy(
            variable_type="수단",
            priority=6,
            confidence_threshold=0.7,
            extraction_type_preference="extractive",
            require_human_review=False,
            max_abstractive_inference=False,
        ),
        "조건": VariableStrategy(
            variable_type="조건",
            priority=7,
            confidence_threshold=0.65,
            extraction_type_preference="abstractive",
            require_human_review=True,
            max_abstractive_inference=True,
        ),
    }

    return HumanStrategyConfig(
        project_name="multilingual_variable_binding",
        language=language,
        variable_strategies=strategies,
    )


def create_korean_strategy() -> HumanStrategyConfig:
    """한국어 특화 인간 전략."""
    config = create_default_strategy("ko")
    config.project_name = "korean_variable_binding"
    return config


def create_english_strategy() -> HumanStrategyConfig:
    """영어 특화 인간 전략."""
    config = create_default_strategy("en")
    config.project_name = "english_variable_binding"
    return config


# ---------------------------------------------------------------------------
# 전략 검증 및 저장
# ---------------------------------------------------------------------------


def validate_strategy(config: HumanStrategyConfig) -> list[str]:
    """
    전략 설정이 유효한지 검증합니다.

    Returns:
        오류 메시지 리스트 (비어 있으면 유효함)
    """
    errors = []

    # 모든 변수가 포함되었는지 확인
    for vt in VARIABLE_TYPES:
        if vt not in config.variable_strategies:
            errors.append(f"변수 '{vt}'에 대한 전략이 정의되지 않았습니다.")

    # 우선순위가 중복되는지 확인
    priorities = [s.priority for s in config.variable_strategies.values()]
    if len(priorities) != len(set(priorities)):
        errors.append("변수 간 우선순위가 중복됩니다.")

    # 신뢰도 임계값 범위 확인
    for vt, strategy in config.variable_strategies.items():
        if not (0.0 <= strategy.confidence_threshold <= 1.0):
            errors.append(f"변수 '{vt}'의 신뢰도 임계값이 범위를 벗어났습니다: {strategy.confidence_threshold}")

    return errors


def strategy_to_dict(config: HumanStrategyConfig) -> dict:
    """전략 설정을 딕셔너리로 변환합니다."""
    return {
        "project_name": config.project_name,
        "language": config.language,
        "version": config.version,
        "global_confidence_threshold": config.global_confidence_threshold,
        "num_consistency_runs": config.num_consistency_runs,
        "consistency_threshold": config.consistency_threshold,
        "use_chain_of_thought": config.use_chain_of_thought,
        "max_abstractive_inference": config.max_abstractive_inference,
        "human_review_ratio": config.human_review_ratio,
        "variable_strategies": {
            vt: {
                "priority": s.priority,
                "confidence_threshold": s.confidence_threshold,
                "extraction_type_preference": s.extraction_type_preference,
                "require_human_review": s.require_human_review,
                "max_abstractive_inference": s.max_abstractive_inference,
            }
            for vt, s in config.variable_strategies.items()
        },
        "created_at": config.created_at,
    }


if __name__ == "__main__":
    # 테스트
    config = create_korean_strategy()
    errors = validate_strategy(config)

    print("=" * 60)
    print("인간 전략 설정 모듈 테스트")
    print("=" * 60)
    print(f"프로젝트: {config.project_name}")
    print(f"언어: {config.language}")
    print(f"검증 오류: {errors if errors else '없음 ✅'}")
    print()

    print("--- 변수별 전략 ---")
    for vt in VARIABLE_TYPES:
        s = config.get_variable_strategy(vt)
        if s:
            print(
                f"{vt:<6} | 우선순위: {s.priority} | "
                f"임계값: {s.confidence_threshold} | "
                f"유형: {s.extraction_type_preference} | "
                f"인간검토: {'예' if s.require_human_review else '아니오'}"
            )
    print()
    print("✅ 인간 전략 설정 모듈 테스트 완료!")
