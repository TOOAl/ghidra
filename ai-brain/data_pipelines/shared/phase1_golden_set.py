"""Phase 1: 골든셋 구축 모듈.

2,000문장 수동 검수 골든셋 + 50,000문장 LLM Teacher 증류 학습셋을
구축한다.

주석 가이드라인: human_language/annotation_guidelines.md 참조.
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

from data_pipelines.schemas.human_language_schema import HumanLanguageItem

# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class VariableAnnotation:
    """단일 변수 주석."""

    variable_type: str  # 시간, 장소, 행위자, 목적, 수단, 조건, 결과
    value: Optional[str] = None  # 추출된 값 또는 None (Not mentioned)
    type: str = "extractive"  # extractive, abstractive, not_mentioned
    confidence: Optional[str] = None  # HIGH, MEDIUM, LOW
    start: Optional[int] = None  # 표면 스팬 시작 인덱스
    end: Optional[int] = None  # 표면 스팬 종료 인덱스 (exclusive)
    reasoning: Optional[str] = None  # 추상적 명제 생성 시 추론 과정


@dataclass
class GoldenSetItem:
    """골든셋 단일 아이템."""

    item_id: str
    language: str  # ko, en, zh, ja, ru
    text: str
    variables: dict[str, VariableAnnotation] = field(default_factory=dict)
    annotator: Optional[str] = None
    annotated_at: Optional[str] = None
    verified: bool = False
    difficulty_level: str = "level_1"  # level_1, level_2, level_3

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "language": self.language,
            "text": self.text,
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
            "annotator": self.annotator,
            "annotated_at": self.annotated_at,
            "verified": self.verified,
            "difficulty_level": self.difficulty_level,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GoldenSetItem":
        variables = {}
        for vt, va_data in data.get("variables", {}).items():
            variables[vt] = VariableAnnotation(
                variable_type=vt,
                value=va_data.get("value"),
                type=va_data.get("type", "extractive"),
                confidence=va_data.get("confidence"),
                start=va_data.get("start"),
                end=va_data.get("end"),
                reasoning=va_data.get("reasoning"),
            )
        return cls(
            item_id=data["item_id"],
            language=data["language"],
            text=data["text"],
            variables=variables,
            annotator=data.get("annotator"),
            annotated_at=data.get("annotated_at"),
            verified=data.get("verified", False),
            difficulty_level=data.get("difficulty_level", "level_1"),
        )


@dataclass
class GoldenSetStats:
    """골든셋 통계."""

    total_items: int = 0
    verified_items: int = 0
    per_language: dict[str, int] = field(default_factory=dict)
    per_variable: dict[str, int] = field(default_factory=dict)
    per_difficulty: dict[str, int] = field(default_factory=dict)
    avg_confidence: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 골든셋 관리자
# ---------------------------------------------------------------------------


class GoldenSetManager:
    """골든셋 (2,000문장 검수 세트) 관리자."""

    VARIABLE_TYPES = (
        "시간",
        "장소",
        "행위자",
        "목적",
        "수단",
        "조건",
        "결과",
    )

    SUPPORTED_LANGUAGES = ("ko", "en", "zh", "ja", "ru")

    DIFFICULTY_LEVELS = ("level_1", "level_2", "level_3")

    def __init__(self, golden_set_dir: str) -> None:
        self.golden_set_dir = Path(golden_set_dir)
        self.golden_set_dir.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, GoldenSetItem] = {}

    def add_item(self, item: GoldenSetItem) -> None:
        """아이템을 골든셋에 추가한다."""
        self.items[item.item_id] = item

    def load_from_jsonl(self, filepath: str) -> int:
        """JSONL 파일에서 골든셋을 로드한다."""
        count = 0
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                item = GoldenSetItem.from_dict(data)
                self.add_item(item)
                count += 1
        return count

    def save_to_jsonl(self, filepath: str) -> None:
        """골든셋을 JSONL 파일로 저장한다."""
        with open(filepath, "w", encoding="utf-8") as f:
            for item in self.items.values():
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    def get_stats(self) -> GoldenSetStats:
        """골든셋 통계를 반환한다."""
        stats = GoldenSetStats()
        stats.total_items = len(self.items)
        stats.verified_items = sum(1 for i in self.items.values() if i.verified)

        for lang in self.SUPPORTED_LANGUAGES:
            stats.per_language[lang] = sum(
                1 for i in self.items.values() if i.language == lang
            )

        for vt in self.VARIABLE_TYPES:
            count = sum(
                1
                for i in self.items.values()
                if i.variables.get(vt) and i.variables[vt].value is not None
            )
            stats.per_variable[vt] = count

        for dl in self.DIFFICULTY_LEVELS:
            stats.per_difficulty[dl] = sum(
                1 for i in self.items.values() if i.difficulty_level == dl
            )

        # 변수별 평균 신뢰도 (HIGH=2, MEDIUM=1, LOW=0)
        conf_map = {"HIGH": 2.0, "MEDIUM": 1.0, "LOW": 0.0}
        for vt in self.VARIABLE_TYPES:
            confs = [
                conf_map.get(i.variables[vt].confidence, 0.0)
                for i in self.items.values()
                if i.variables.get(vt)
                and i.variables[vt].confidence
                and i.variables[vt].confidence in conf_map
            ]
            if confs:
                stats.avg_confidence[vt] = sum(confs) / len(confs)

        return stats

    def print_stats(self) -> None:
        """통계를 출력한다."""
        stats = self.get_stats()
        print("=" * 60)
        print("골든셋 통계")
        print("=" * 60)
        print(f"총 항목 수: {stats.total_items}")
        print(f"검수 완료: {stats.verified_items}")
        print(f"\n언어별 분포:")
        for lang, count in stats.per_language.items():
            print(f"  {lang}: {count}")
        print(f"\n난이도별 분포:")
        for dl, count in stats.per_difficulty.items():
            print(f"  {dl}: {count}")
        print(f"\n변수별 주석 수 (값이 있는 항목):")
        for vt, count in stats.per_variable.items():
            print(f"  {vt}: {count}")
        print(f"\n변수별 평균 신뢰도:")
        for vt, avg in stats.avg_confidence.items():
            print(f"  {vt}: {avg:.2f}")
        print("=" * 60)


def create_golden_set_manager(
    golden_set_dir: str,
) -> GoldenSetManager:
    return GoldenSetManager(golden_set_dir)


# ---------------------------------------------------------------------------
# 샘플 데이터 생성 (테스트용)
# ---------------------------------------------------------------------------


def create_sample_golden_set(
    manager: GoldenSetManager,
    num_items_per_lang: int = 10,
) -> None:
    """테스트용 샘플 골든셋을 생성한다."""
    samples = {
        "ko": [
            {
                "text": "어제 지민이가 학교에서 숙제를 했어.",
                "variables": {
                    "시간": {"value": "어제", "type": "extractive", "confidence": "HIGH", "start": 0, "end": 2},
                    "장소": {"value": "학교에서", "type": "extractive", "confidence": "HIGH", "start": 7, "end": 12},
                    "행위자": {"value": "지민이가", "type": "extractive", "confidence": "HIGH", "start": 3, "end": 7},
                    "목적": {"value": "숙제를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reasoning": "숙제 행위에서 학습 목적 유추"},
                    "수단": {"value": None, "type": "not_mentioned", "confidence": None},
                    "조건": {"value": None, "type": "not_mentioned", "confidence": None},
                    "결과": {"value": "숙제를 함", "type": "abstractive", "confidence": "MEDIUM", "reasoning": "행위 자체를 결과로 간주"},
                },
                "difficulty_level": "level_1",
            },
            {
                "text": "소방관이 불타는 집에서 아이를 구했다.",
                "variables": {
                    "시간": {"value": None, "type": "not_mentioned", "confidence": None},
                    "장소": {"value": "불타는 집", "type": "extractive", "confidence": "HIGH", "start": 7, "end": 13},
                    "행위자": {"value": "소방관이", "type": "extractive", "confidence": "HIGH", "start": 0, "end": 4},
                    "목적": {"value": "아이를 구하기 위해", "type": "abstractive", "confidence": "HIGH", "reasoning": "구했다는 행위에서 아이 구출 목적 유추"},
                    "수단": {"value": None, "type": "not_mentioned", "confidence": None},
                    "조건": {"value": "집이 불타고 있음", "type": "abstractive", "confidence": "MEDIUM", "reasoning": "명사 수식구 '불타는'을 서술 명제로 정규화"},
                    "결과": {"value": "아이가 구해짐", "type": "abstractive", "confidence": "HIGH", "reasoning": "구했다는 상태 변화 결과"},
                },
                "difficulty_level": "level_2",
            },
        ],
        "en": [
            {
                "text": "Yesterday, Jane Smith took the train to the office in Tokyo to meet a client.",
                "variables": {
                    "시간": {"value": "Yesterday", "type": "extractive", "confidence": "HIGH", "start": 0, "end": 8},
                    "장소": {"value": "the office in Tokyo", "type": "extractive", "confidence": "HIGH", "start": 34, "end": 55},
                    "행위자": {"value": "Jane Smith", "type": "extractive", "confidence": "HIGH", "start": 9, "end": 19},
                    "목적": {"value": "to meet a client", "type": "abstractive", "confidence": "HIGH", "reasoning": "infinitive phrase indicating purpose"},
                    "수단": {"value": "the train", "type": "extractive", "confidence": "HIGH", "start": 21, "end": 30},
                    "조건": {"value": None, "type": "not_mentioned", "confidence": None},
                    "결과": {"value": "met a client", "type": "abstractive", "confidence": "MEDIUM", "reasoning": "purpose fulfillment as result"},
                },
                "difficulty_level": "level_1",
            },
        ],
    }

    idx = 0
    for lang, items in samples.items():
        for i, sample in enumerate(items[:num_items_per_lang]):
            item = GoldenSetItem(
                item_id=f"{lang}_sample_{i:04d}",
                language=lang,
                text=sample["text"],
                variables={
                    vt: VariableAnnotation(
                        variable_type=vt,
                        value=sample["variables"][vt]["value"],
                        type=sample["variables"][vt]["type"],
                        confidence=sample["variables"][vt]["confidence"],
                        start=sample["variables"][vt].get("start"),
                        end=sample["variables"][vt].get("end"),
                        reasoning=sample["variables"][vt].get("reasoning"),
                    )
                    for vt in GoldenSetManager.VARIABLE_TYPES
                },
                annotator="system_sample",
                annotated_at=datetime.now().isoformat(),
                verified=True,
                difficulty_level=sample["difficulty_level"],
            )
            manager.add_item(item)
            idx += 1

    print(f"샘플 골든셋 {idx}개 항목 생성 완료")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = create_golden_set_manager(tmpdir)
        create_sample_golden_set(manager, num_items_per_lang=5)
        manager.print_stats()
