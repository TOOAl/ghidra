"""LLM Teacher 증류 파이프라인.

고성능 LLM(Teacher)을 사용하여 50,000문장을 자동 라벨링하고,
Self-Consistency 필터링으로 신뢰할 수 있는 데이터만 선별한다.

실제 LLM 호출은 사용자가 외부 환경에서 수행해야 하며,
이 모듈은 인터페이스와 필터링 로직을 제공한다.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.shared.phase1_golden_set import (
    GoldenSetItem,
    VariableAnnotation,
)


@dataclass
class DistillationConfig:
    """증류 설정."""

    teacher_model: str  # 예: "gpt-4o", "claude-3-5-sonnet", "gemini-2.5-pro", "amazon-ergo"
    api_endpoint: Optional[str] = None
    api_key_env: Optional[str] = None
    num_samples_per_sentence: int = 3  # Self-Consistency를 위한 반복 횟수
    consistency_threshold: float = 0.67  # 3회 중 2회 이상 동의하면 통과
    max_sentences: int = 50000
    difficulty_levels: tuple[str, ...] = ("level_1", "level_2", "level_3")


@dataclass
class TeacherLabelResult:
    """Teacher LLM의 단일 라벨링 결과."""

    sentence_id: str
    text: str
    language: str
    variables: dict[str, VariableAnnotation]
    reasoning: Optional[str] = None
    confidence: Optional[float] = None  # Teacher가 자기 확신도를 0~1로 표현
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class DistilledItem:
    """증류된 최종 아이템 (Self-Consistency 필터링 후)."""

    item_id: str
    text: str
    language: str
    variables: dict[str, VariableAnnotation]
    consensus_count: int  # 동의한 Teacher 실행 횟수
    total_runs: int  # 전체 Teacher 실행 횟수
    consensus_ratio: float  # consensus_count / total_runs
    difficulty_level: str
    source: str = "llm_teacher"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "language": self.language,
            "variables": {
                vt: {
                    "value": va.value,
                    "type": va.type,
                    "confidence": va.confidence,
                    "start": va.start,
                    "end": va.end,
                    "reasoning": va.reasoning,
                }
                for vt, va in self.variables.items()
            },
            "consensus_count": self.consensus_count,
            "total_runs": self.total_runs,
            "consensus_ratio": self.consensus_ratio,
            "difficulty_level": self.difficulty_level,
            "source": self.source,
            "created_at": self.created_at,
        }


class LLMTeacherClient:
    """
    외부 LLM Teacher를 호출하는 클라이언트.

    실제 API 호출은 사용자가 구현해야 하며,
    이 클래스는 인터페이스만 정의한다.
    """

    def __init__(self, config: DistillationConfig) -> None:
        self.config = config

    def label_sentence(
        self,
        sentence_id: str,
        text: str,
        language: str,
    ) -> TeacherLabelResult:
        """
        단일 문장에 대해 7개 변수를 라벨링한다.

        사용자가 실제 LLM API를 호출하도록 구현해야 한다.
        """
        raise NotImplementedError(
            "사용자가 실제 LLM API를 호출하도록 구현해야 합니다."
        )


class OpenAILikeTeacherClient(LLMTeacherClient):
    """
    OpenAI 호환 API를 사용하는 Teacher 클라이언트 예시.

    사용자가 API 키와 엔드포인트를 설정하여 사용할 수 있다.
    """

    def __init__(self, config: DistillationConfig) -> None:
        super().__init__(config)
        self.api_key = os.environ.get(config.api_key_env or "OPENAI_API_KEY", "")
        self.endpoint = config.api_endpoint or "https://api.openai.com/v1/chat/completions"

    def label_sentence(
        self,
        sentence_id: str,
        text: str,
        language: str,
    ) -> TeacherLabelResult:
        """
        실제 구현 예시 (주석 처리):
        import requests
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.config.teacher_model,
            "messages": [
                {"role": "system", "content": "You are a linguistic expert..."},
                {"role": "user", "content": f"Label this sentence: {text}"}
            ],
            "temperature": 0.3,
        }
        response = requests.post(self.endpoint, headers=headers, json=payload)
        ...
        """
        raise NotImplementedError(
            "OpenAI 호환 API 호출 로직을 사용자가 구현해야 합니다."
        )


class SelfConsistencyFilter:
    """
    Self-Consistency 필터.

    동일한 문장에 대해 Teacher를 여러 번 실행하고,
    다수의 결과가 일치할 때만 최종 라벨로 채택한다.
    """

    VARIABLE_TYPES = (
        "시간",
        "장소",
        "행위자",
        "목적",
        "수단",
        "조건",
        "결과",
    )

    def __init__(self, threshold: float = 0.67) -> None:
        self.threshold = threshold

    def filter(
        self,
        results: list[TeacherLabelResult],
    ) -> Optional[DistilledItem]:
        """
        여러 실행 결과를 Self-Consistency로 필터링한다.

        Args:
            results: 동일한 문장에 대한 Teacher 실행 결과 리스트

        Returns:
            필터링을 통과한 DistilledItem, 또는 None (통과 실패)
        """
        if not results:
            return None

        text = results[0].text
        language = results[0].language
        total_runs = len(results)

        # 변수별로 값이 일치하는 횟수를 세기
        variable_votes: dict[str, dict[str, int]] = {}
        for vt in self.VARIABLE_TYPES:
            variable_votes[vt] = {}

        for result in results:
            for vt in self.VARIABLE_TYPES:
                va = result.variables.get(vt)
                if va is None:
                    continue
                key = (
                    va.value,
                    va.type,
                    va.confidence,
                )
                variable_votes[vt][key] = variable_votes[vt].get(key, 0) + 1

        # 합의된 값만 선택
        final_variables: dict[str, VariableAnnotation] = {}
        consensus_count = 0

        for vt in self.VARIABLE_TYPES:
            votes = variable_votes.get(vt, {})
            if not votes:
                # 모든 실행에서 해당 변수가 없음
                final_variables[vt] = VariableAnnotation(
                    variable_type=vt,
                    value=None,
                    type="not_mentioned",
                    confidence=None,
                )
                continue

            # 가장 많이 나온 값을 선택
            best_key = max(votes, key=votes.get)
            best_count = votes[best_key]
            ratio = best_count / total_runs

            if ratio >= self.threshold:
                value, var_type, confidence = best_key
                final_variables[vt] = VariableAnnotation(
                    variable_type=vt,
                    value=value,
                    type=var_type or "extractive",
                    confidence=confidence,
                    start=None,  # Teacher 실행 결과에 따라 채울 수 있음
                    end=None,
                    reasoning=None,
                )
                consensus_count += 1
            else:
                # 합의 불충분 -> Not mentioned로 처리
                final_variables[vt] = VariableAnnotation(
                    variable_type=vt,
                    value=None,
                    type="not_mentioned",
                    confidence=None,
                )

        consensus_ratio = consensus_count / len(self.VARIABLE_TYPES)

        item_id = f"distilled_{sentence_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        return DistilledItem(
            item_id=item_id,
            text=text,
            language=language,
            variables=final_variables,
            consensus_count=consensus_count,
            total_runs=total_runs,
            consensus_ratio=consensus_ratio,
            difficulty_level="level_1",  # 사용자가 난이도 재할당 필요
        )


class DistillationPipeline:
    """
    LLM Teacher 증류 파이프라인 전체 관리자.
    """

    def __init__(
        self,
        config: DistillationConfig,
        output_dir: str = "ai-brain/data_pipelines/human_language/processed/distilled_set",
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.teacher_client = OpenAILikeTeacherClient(config)
        self.consistency_filter = SelfConsistencyFilter(
            threshold=config.consistency_threshold
        )

        self.distilled_items: list[DistilledItem] = []
        self.skipped_count = 0

    def run(
        self,
        sentences: list[dict],
    ) -> list[DistilledItem]:
        """
        문장 리스트에 대해 증류를 수행한다.

        Args:
            sentences: [{"sentence_id": str, "text": str, "language": str}, ...]

        Returns:
            필터링을 통과한 DistilledItem 리스트
        """
        for sentence in sentences[: self.config.max_sentences]:
            sentence_id = sentence["sentence_id"]
            text = sentence["text"]
            language = sentence.get("language", "ko")

            print(f"처리 중: {sentence_id} - {text[:50]}...")

            # Teacher를 num_samples_per_sentence 번 실행
            results: list[TeacherLabelResult] = []
            for run_idx in range(self.config.num_samples_per_sentence):
                try:
                    result = self.teacher_client.label_sentence(
                        sentence_id=f"{sentence_id}_run{run_idx}",
                        text=text,
                        language=language,
                    )
                    results.append(result)
                except Exception as e:
                    print(f"  Teacher 호출 실패 (run {run_idx}): {e}")
                    continue

            if not results:
                self.skipped_count += 1
                print(f"  스킵: Teacher 결과 없음")
                continue

            # Self-Consistency 필터링
            distilled = self.consistency_filter.filter(results)
            if distilled is None:
                self.skipped_count += 1
                print(f"  스킵: Self-Consistency 불충분")
                continue

            self.distilled_items.append(distilled)
            print(
                f"  통과: 합의 {distilled.consensus_count}/"
                f"{len(self.VARIABLE_TYPES if hasattr(self, 'VARIABLE_TYPES') else 7)} "
                f"(비율: {distilled.consensus_ratio:.2f})"
            )

        return self.distilled_items

    def save_to_jsonl(self, filepath: Optional[str] = None) -> str:
        """증류된 결과를 JSONL로 저장한다."""
        if filepath is None:
            filepath = str(
                self.output_dir / f"distilled_set_{datetime.now().strftime('%Y%m%d')}.jsonl"
            )

        with open(filepath, "w", encoding="utf-8") as f:
            for item in self.distilled_items:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

        print(f"증류된 데이터 저장: {filepath} ({len(self.distilled_items)}개)")
        print(f"스킵된 문장: {self.skipped_count}개")
        return filepath

    def print_stats(self) -> None:
        """통계를 출력한다."""
        print("=" * 60)
        print("LLM Teacher 증류 통계")
        print("=" * 60)
        print(f"총 증류 항목: {len(self.distilled_items)}")
        print(f"스킵된 문장: {self.skipped_count}")
        print(f"합의 임계값: {self.config.consistency_threshold}")
        print(f"Teacher 실행 횟수: {self.config.num_samples_per_sentence}")
        print("=" * 60)


def create_distillation_pipeline(
    config: DistillationConfig,
    output_dir: Optional[str] = None,
) -> DistillationPipeline:
    return DistillationPipeline(config, output_dir or "ai-brain/data_pipelines/human_language/processed/distilled_set")
