"""
실제 주석 데이터 로더 (Load Annotated Data)

생성된 다국어 주석 데이터를 학습 파이프라인에서 사용할 수 있는 형식으로 로드합니다.

실행 방법:
    python load_annotated_data.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_DATA_DIR = Path(__file__).resolve().parent

VARIABLE_TYPES = ("시간", "장소", "행위자", "목적", "수단", "조건", "결과")

LANGUAGE_VARIABLE_MAP = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "行위자", "目的", "手段", "条件", "结果"),
    "ja": ("時間", "場所", "行動者", "目的", "手段", "条件", "結果"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "результат"),
}


@dataclass
class AnnotatedSample:
    """주석이 달린 단일 샘플."""
    item_id: str
    text: str
    language: str
    variables: dict
    source: str = "manual_annotation"


@dataclass
class AnnotatedDataset:
    """다국어 주석 데이터셋."""
    samples: list[AnnotatedSample] = field(default_factory=list)
    language_counts: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.samples)

    def get_by_language(self, language: str) -> list[AnnotatedSample]:
        """특정 언어의 샘플만 반환합니다."""
        return [s for s in self.samples if s.language == language]

    def get_statistics(self) -> dict:
        """데이터셋 통계를 반환합니다."""
        stats = {
            "total_samples": len(self.samples),
            "by_language": {},
            "by_variable": {},
        }

        for lang in ("ko", "en", "zh", "ja", "ru"):
            lang_samples = self.get_by_language(lang)
            stats["by_language"][lang] = len(lang_samples)

        for vt in VARIABLE_TYPES:
            count = 0
            for s in self.samples:
                var_names = LANGUAGE_VARIABLE_MAP.get(s.language, VARIABLE_TYPES)
                # Find the Korean equivalent
                ko_vt = VARIABLE_TYPES[var_names.index(vt)] if vt in var_names else vt
                if ko_vt in s.variables:
                    va = s.variables[ko_vt] if ko_vt in s.variables else s.variables.get(vt, {})
                    if va.get("value") is not None:
                        count += 1
            stats["by_variable"][vt] = count

        return stats


def load_annotated_data(
    data_dir: Optional[Path] = None,
    languages: Optional[list[str]] = None,
) -> AnnotatedDataset:
    """
    주석 데이터 파일을 로드합니다.

    Args:
        data_dir: 데이터 디렉토리 경로 (기본값: ai-brain/data/annotated)
        languages: 로드할 언어 리스트 (기본값: 모든 언어)

    Returns:
        AnnotatedDataset
    """
    if data_dir is None:
        data_dir = _DATA_DIR / "annotated"

    if languages is None:
        languages = ["ko", "en", "zh", "ja", "ru"]

    dataset = AnnotatedDataset()

    for lang in languages:
        file_path = data_dir / f"{lang}_annotated.jsonl"
        if not file_path.exists():
            print(f"⚠️ 파일 없음: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)

                sample = AnnotatedSample(
                    item_id=obj["item_id"],
                    text=obj["text"],
                    language=obj["language"],
                    variables=obj["variables"],
                    source=obj.get("source", "manual_annotation"),
                )
                dataset.samples.append(sample)

        dataset.language_counts[lang] = len(dataset.get_by_language(lang))
        print(f"✅ {lang.upper()}: {dataset.language_counts[lang]}개 샘플 로드")

    return dataset


def dataset_to_training_format(
    dataset: AnnotatedDataset,
) -> list[dict]:
    """
    데이터셋을 학습 파이프라인용 형식으로 변환합니다.

    Returns:
        [{"item_id": "...", "text": "...", "language": "...", "variables": {...}}, ...]
    """
    training_data = []
    for sample in dataset.samples:
        training_data.append({
            "item_id": sample.item_id,
            "text": sample.text,
            "language": sample.language,
            "variables": sample.variables,
            "source": sample.source,
        })
    return training_data


if __name__ == "__main__":
    print("=" * 60)
    print("실제 주석 데이터 로더 테스트")
    print("=" * 60)

    dataset = load_annotated_data()
    stats = dataset.get_statistics()

    print(f"\n총 샘플 수: {stats['total_samples']}")
    print("\n언어별 분포:")
    for lang, count in stats["by_language"].items():
        print(f"  {lang.upper()}: {count}개")

    print("\n변수별 주석된 값 수:")
    for vt, count in stats["by_variable"].items():
        print(f"  {vt}: {count}개")

    # 학습 형식 변환 테스트
    training_data = dataset_to_training_format(dataset)
    print(f"\n학습 형식 데이터: {len(training_data)}개")
    print(f"첫 번째 샘플: {training_data[0]['item_id']} - {training_data[0]['text'][:50]}...")

    print("\n✅ 데이터 로더 테스트 완료!")
