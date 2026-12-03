"""
LLM Teacher 프롬프트 모듈

더 적은 양의 주석 데이터로도 더 높은 성능을 내기 위해,
고성능 LLM(Teacher)을 똑똑하게 프롬프팅하여 자동 라벨링 품질을 높입니다.

주요 기능:
1. 7개 변수 주석 가이드라인 기반 프롬프트 템플릿
2. Few-shot 예시 포함 (모범 답안)
3. Self-Consistency 검증 (동일 문장 여러 번 라벨링 → 일치하는 것만 채택)
4. Chain-of-Thought (단계적 추론) 유도
5. 불확실한 경우 "Not mentioned"로 명시하도록 유도

실행 방법:
    python llm_teacher_prompt.py
"""

from __future__ import annotations

import json
import hashlib
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.curriculum_learning import VARIABLE_TYPES

# ---------------------------------------------------------------------------
# 7개 변수 주석 가이드라인 (LLM Teacher용)
# ---------------------------------------------------------------------------

VARIABLE_GUIDELINES_KO = """
당신은 다국어 상황 변수 바인딩 전문가입니다.
주어진 문장에서 7개의 상황 변수를 추출해야 합니다.

변수 정의:
1. 시간 (Time): 사건이 발생한 시점, 요일, 날짜, 기간 (예: 어제, 2024년 3월 15일)
2. 장소 (Place): 사건이 발생한 물리적/추상적 위치 (예: 학교, 도쿄, 부산)
3. 행위자 (Actor): 행동을 주체적으로 수행한 사람이나 조직 (예: 지민, 소방관, 엄마)
4. 목적 (Purpose): 행동을 수행한 의도나 목적 (원문에 명시되지 않을 수 있음, 추론 필요)
5. 수단 (Means): 행동을 수행하기 위해 사용된 도구, 방법, 수단 (예: 버스, 기차, 자전거)
6. 조건 (Condition): 행동이 성립하기 위한 전제 조건이나 상황 (예: 비 오는 날, 불타는 집)
7. 결과 (Result): 행동으로 인해 발생한 상태 변화나 최종 상태 (예: 구해졌다, 열렸다)

주석 규칙:
- 원문에 명시적으로 나타난 값은 그대로 추출 (표면 추출형)
- 원문에 없지만 문맥에서 합리적으로 유추할 수 있는 경우 추론된 명제 작성 (추상적 명제형)
- 전혀 단서가 없는 경우 "Not mentioned"로 표기
- 한국어 조사/어미가 정확히 포함되도록 함 (예: "지민이가" vs "지민이")
- 신뢰도가 낮으면 "Not mentioned"로 표기 (과신하지 않음)

출력 형식 (JSON):
{
  "시간": {"값": "어제", "타입": "extractive", "신뢰도": "HIGH", "근거": "문장에 '어제'가 명시적으로 나타남"},
  "장소": {"값": "학교에서", "타입": "extractive", "신뢰도": "HIGH", "근거": "문장에 '학교에서'가 명시적으로 나타남"},
  ...
  "수단": {"값": null, "타입": "not_mentioned", "신뢰도": null, "근거": "문장에 수단에 대한 언급이 없음"}
}

신뢰도 등급:
- HIGH: 원문에 명확히 나타남, 이견 없음
- MEDIUM: 문맥에서 유추 필요, 합리적 범위 내
- LOW: 추론이 불확실, 여러 해석 가능
"""

VARIABLE_GUIDELINES_EN = """
You are an expert in multilingual situation variable binding.
Extract 7 situation variables from the given sentence.

Variable definitions:
1. Time: When the event occurred (e.g., yesterday, March 15, 2024)
2. Place: Where the event occurred (e.g., school, Tokyo, Busan)
3. Actor: Who performed the action (e.g., Jimin, firefighter, mom)
4. Purpose: The intent/purpose of the action (may not be explicitly stated, inference needed)
5. Means: Tool/method used to perform the action (e.g., bus, train, bicycle)
6. Condition: Precondition/situation for the action (e.g., rainy day, burning house)
7. Result: State change/final state caused by the action (e.g., rescued, opened)

Annotation rules:
- Extract explicitly stated values as-is (extractive type)
- If not explicit but reasonably inferable from context, write inferred proposition (abstractive type)
- If no clue at all, mark as "Not mentioned"
- Include articles/prepositions correctly (e.g., "in Tokyo" vs "Tokyo")
- Mark as "Not mentioned" if confidence is low (do not overconfident)

Output format (JSON):
{
  "시간": {"value": "yesterday", "type": "extractive", "confidence": "HIGH", "reason": "'yesterday' is explicitly stated in the sentence"},
  ...
}

Confidence levels:
- HIGH: Clearly stated in text, no disagreement
- MEDIUM: Needs contextual inference, within reasonable range
- LOW: Uncertain inference, multiple interpretations possible
"""

# 다국어 가이드라인 매핑
LANGUAGE_GUIDELINES = {
    "ko": VARIABLE_GUIDELINES_KO,
    "en": VARIABLE_GUIDELINES_EN,
    "zh": VARIABLE_GUIDELINES_KO,  # 한국어 가이드라인 재사용 (번역 필요 시 확장)
    "ja": VARIABLE_GUIDELINES_KO,
    "ru": VARIABLE_GUIDELINES_KO,
}


# ---------------------------------------------------------------------------
# Few-shot 예시 (모범 답안)
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES_KO = [
    {
        "text": "어제 지민이가 학교에서 숙제를 했어.",
        "annotation": {
            "시간": {"value": "어제", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '어제'가 명시적으로 나타남"},
            "장소": {"value": "학교에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '학교에서'가 명시적으로 나타남"},
            "행위자": {"value": "지민이가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '지민이가'가 명시적으로 나타남"},
            "목적": {"value": "숙제를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "숙제 행위에서 학습 목적을 유추"},
            "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
            "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
            "결과": {"value": "숙제를 함", "type": "abstractive", "confidence": "MEDIUM", "reason": "행위 자체를 결과 상태로 간주"},
        },
    },
    {
        "text": "소방관이 불타는 집에서 아이를 구했다.",
        "annotation": {
            "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
            "장소": {"value": "불타는 집", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '불타는 집'이 명시적으로 나타남"},
            "행위자": {"value": "소방관이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '소방관이'가 명시적으로 나타남"},
            "목적": {"value": "아이를 구하기 위해", "type": "abstractive", "confidence": "HIGH", "reason": "구했다는 행위에서 아이 구출 목적 유추"},
            "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
            "조건": {"value": "집이 불타고 있음", "type": "abstractive", "confidence": "MEDIUM", "reason": "명사 수식구 '불타는'을 서술 명제로 정규화"},
            "결과": {"value": "아이가 구해짐", "type": "abstractive", "confidence": "HIGH", "reason": "구했다는 상태 변화 결과"},
        },
    },
]

FEW_SHOT_EXAMPLES_EN = [
    {
        "text": "Yesterday, Jane Smith took the train to the office in Tokyo to meet a client.",
        "annotation": {
            "시간": {"value": "Yesterday", "type": "extractive", "confidence": "HIGH", "reason": "'Yesterday' is explicitly stated"},
            "장소": {"value": "the office in Tokyo", "type": "extractive", "confidence": "HIGH", "reason": "'the office in Tokyo' is explicitly stated"},
            "행위자": {"value": "Jane Smith", "type": "extractive", "confidence": "HIGH", "reason": "'Jane Smith' is explicitly stated"},
            "목적": {"value": "to meet a client", "type": "abstractive", "confidence": "HIGH", "reason": "infinitive phrase indicating purpose"},
            "수단": {"value": "the train", "type": "extractive", "confidence": "HIGH", "reason": "'the train' is explicitly stated"},
            "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition mentioned"},
            "결과": {"value": "met a client", "type": "abstractive", "confidence": "MEDIUM", "reason": "purpose fulfillment as result"},
        },
    },
]

FEW_SHOT_EXAMPLES = {
    "ko": FEW_SHOT_EXAMPLES_KO,
    "en": FEW_SHOT_EXAMPLES_EN,
}


# ---------------------------------------------------------------------------
# 프롬프트 생성기
# ---------------------------------------------------------------------------


@dataclass
class PromptConfig:
    """프롬프트 설정."""
    language: str = "ko"
    num_few_shot: int = 2
    use_chain_of_thought: bool = True
    use_self_consistency: bool = True
    num_consistency_runs: int = 3
    consistency_threshold: float = 0.67


class PromptGenerator:
    """
    LLM Teacher를 위한 프롬프트 생성기.

    7개 변수 주석 가이드라인, Few-shot 예시, Chain-of-Thought를
    결합하여 고품질 자동 라벨링을 유도합니다.
    """

    def __init__(self, config: Optional[PromptConfig] = None) -> None:
        self.config = config or PromptConfig()

    def generate_system_prompt(self, language: str = "ko") -> str:
        """
        시스템 프롬프트 생성 (LLM의 역할과 임무 정의).
        """
        guidelines = LANGUAGE_GUIDELINES.get(language, VARIABLE_GUIDELINES_KO)

        system_prompt = f"""당신은 다국어 상황 변수 바인딩 전문가 AI입니다.
주어진 문장에서 7개의 상황 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)를
정확하게 추출해야 합니다.

{guidelines}

중요 원칙:
1. 원문에 없는 내용을 억지로 추론하지 마십시오.
2. 신뢰도가 낮은 경우 "Not mentioned"로 표기하십시오.
3. 모든 출력은 JSON 형식으로만 제공하십시오.
4. 한국어 조사/어미를 정확히 포함하십시오.

답변은 반드시 JSON 객체 하나만 출력하십시오. 다른 설명은 필요 없습니다."""
        return system_prompt

    def generate_user_prompt(
        self,
        text: str,
        language: str = "ko",
        few_shot_examples: Optional[list] = None,
    ) -> str:
        """
        사용자 프롬프트 생성 (실제 문장 + Few-shot 예시).
        """
        few_shot = few_shot_examples or FEW_SHOT_EXAMPLES.get(language, [])

        prompt_parts = [
            "다음 문장에서 7개의 상황 변수를 추출하십시오.\n",
            "출력 형식은 위에서 설명한 JSON 형식을 따르십시오.\n",
        ]

        # Few-shot 예시 추가
        if few_shot:
            prompt_parts.append("[예시]")
            for i, example in enumerate(few_shot[: self.config.num_few_shot], 1):
                prompt_parts.append(f"예시 {i}: {example['text']}")
                prompt_parts.append(f"답변 {i}: {json.dumps(example['annotation'], ensure_ascii=False)}")
                prompt_parts.append("")

        # Chain-of-Thought 유도
        if self.config.use_chain_of_thought:
            prompt_parts.append("[추론 과정]")
            prompt_parts.append("각 변수에 대해 다음과 같이 생각하십시오:")
            prompt_parts.append("1. 원문에 해당 변수에 대한 단서가 있는가?")
            prompt_parts.append("2. 있는가? 그 값은 무엇인가? (표면 추출형)")
            prompt_parts.append("3. 없는가? 문맥에서 합리적으로 유추할 수 있는가? (추상적 명제형)")
            prompt_parts.append("4. 전혀 단서가 없는가? (Not mentioned)")
            prompt_parts.append("5. 신뢰도는 어떤가? (HIGH/MEDIUM/LOW)")
            prompt_parts.append("")

        # 실제 입력
        prompt_parts.append(f"[입력 문장]")
        prompt_parts.append(text)
        prompt_parts.append("")
        prompt_parts.append("[출력]")

        return "\n".join(prompt_parts)

    def generate_batch_prompts(
        self,
        sentences: list[dict],
        language: str = "ko",
    ) -> list[dict]:
        """
        여러 문장에 대한 프롬프트 리스트를 생성합니다.
        """
        prompts = []
        for sentence in sentences:
            prompt = {
                "item_id": sentence.get("item_id", ""),
                "text": sentence.get("text", ""),
                "language": sentence.get("language", language),
                "system_prompt": self.generate_system_prompt(language),
                "user_prompt": self.generate_user_prompt(
                    sentence.get("text", ""),
                    language,
                ),
                "num_consistency_runs": self.config.num_consistency_runs,
                "consistency_threshold": self.config.consistency_threshold,
            }
            prompts.append(prompt)
        return prompts


# ---------------------------------------------------------------------------
# Self-Consistency 필터
# ---------------------------------------------------------------------------


@dataclass
class ConsistencyResult:
    """Self-Consistency 검증 결과."""
    item_id: str
    text: str
    language: str
    final_annotation: dict
    consensus_count: int
    total_runs: int
    consensus_ratio: float
    passed: bool
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


class SelfConsistencyFilter:
    """
    Self-Consistency 필터.

    동일한 문장에 대해 LLM Teacher를 여러 번 실행하고,
    다수의 결과가 일치할 때만 최종 라벨로 채택합니다.
    """

    VARIABLE_TYPES = VARIABLE_TYPES

    def __init__(self, threshold: float = 0.67) -> None:
        self.threshold = threshold

    def filter(
        self,
        results: list[dict],
    ) -> Optional[ConsistencyResult]:
        """
        여러 실행 결과를 Self-Consistency로 필터링합니다.

        Args:
            results: 동일한 문장에 대한 LLM Teacher 실행 결과 리스트

        Returns:
            필터링을 통과한 ConsistencyResult, 또는 None (통과 실패)
        """
        if not results:
            return None

        text = results[0].get("text", "")
        language = results[0].get("language", "ko")
        item_id = results[0].get("item_id", "")
        total_runs = len(results)

        # 변수별로 값이 일치하는 횟수를 세기
        variable_votes: dict[str, dict[str, int]] = {}
        for vt in self.VARIABLE_TYPES:
            variable_votes[vt] = {}

        for result in results:
            annotation = result.get("annotation", {})
            for vt in self.VARIABLE_TYPES:
                va = annotation.get(vt, {})
                if va is None:
                    continue
                key = (
                    va.get("value"),
                    va.get("type"),
                    va.get("confidence"),
                )
                variable_votes[vt][key] = variable_votes[vt].get(key, 0) + 1

        # 합의된 값만 선택
        final_annotation: dict = {}
        consensus_count = 0

        for vt in self.VARIABLE_TYPES:
            votes = variable_votes.get(vt, {})
            if not votes:
                final_annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "모든 실행에서 해당 변수가 없음",
                }
                continue

            # 가장 많이 나온 값을 선택
            best_key = max(votes, key=votes.get)
            best_count = votes[best_key]
            ratio = best_count / total_runs

            if ratio >= self.threshold:
                value, var_type, confidence = best_key
                final_annotation[vt] = {
                    "value": value,
                    "type": var_type,
                    "confidence": confidence,
                    "reason": f"{total_runs}회 중 {best_count}회 합의",
                }
                consensus_count += 1
            else:
                final_annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": f"합의 불충분 (비율: {ratio:.2f} < {self.threshold})",
                }

        consensus_ratio = consensus_count / len(self.VARIABLE_TYPES)
        passed = consensus_ratio >= self.threshold

        return ConsistencyResult(
            item_id=item_id,
            text=text,
            language=language,
            final_annotation=final_annotation,
            consensus_count=consensus_count,
            total_runs=total_runs,
            consensus_ratio=consensus_ratio,
            passed=passed,
        )

    def filter_batch(
        self,
        batch_results: list[dict],
    ) -> list[ConsistencyResult]:
        """
        여러 실행 결과를 그룹화하여 필터링합니다.
        """
        # item_id별로 그룹화
        grouped: dict[str, list[dict]] = {}
        for result in batch_results:
            item_id = result.get("item_id", "unknown")
            if item_id not in grouped:
                grouped[item_id] = []
            grouped[item_id].append(result)

        # 각 그룹별로 필터링
        filtered_results = []
        for item_id, results in grouped.items():
            result = self.filter(results)
            if result is not None:
                filtered_results.append(result)

        return filtered_results


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_prompt_generator(
    language: str = "ko",
    num_few_shot: int = 2,
    use_chain_of_thought: bool = True,
    use_self_consistency: bool = True,
    num_consistency_runs: int = 3,
    consistency_threshold: float = 0.67,
) -> PromptGenerator:
    """프롬프트 생성기를 생성합니다."""
    config = PromptConfig(
        language=language,
        num_few_shot=num_few_shot,
        use_chain_of_thought=use_chain_of_thought,
        use_self_consistency=use_self_consistency,
        num_consistency_runs=num_consistency_runs,
        consistency_threshold=consistency_threshold,
    )
    return PromptGenerator(config)


def create_self_consistency_filter(
    threshold: float = 0.67,
) -> SelfConsistencyFilter:
    """Self-Consistency 필터를 생성합니다."""
    return SelfConsistencyFilter(threshold=threshold)


def generate_prompt_for_sentence(
    text: str,
    language: str = "ko",
) -> dict:
    """
    단일 문장에 대한 프롬프트를 생성합니다 (편의 함수).
    """
    generator = create_prompt_generator(language=language)
    return {
        "system_prompt": generator.generate_system_prompt(language),
        "user_prompt": generator.generate_user_prompt(text, language),
    }


if __name__ == "__main__":
    # 테스트
    generator = create_prompt_generator(language="ko")

    print("=" * 60)
    print("LLM Teacher 프롬프트 생성기 테스트")
    print("=" * 60)

    system_prompt = generator.generate_system_prompt("ko")
    user_prompt = generator.generate_user_prompt(
        "어제 지민이가 학교에서 숙제를 했어.",
        language="ko",
    )

    print("\n[시스템 프롬프트]")
    print(system_prompt[:500] + "...")

    print("\n[사용자 프롬프트]")
    print(user_prompt[:800] + "...")

    print("\n✅ LLM Teacher 프롬프트 모듈 테스트 완료!")
