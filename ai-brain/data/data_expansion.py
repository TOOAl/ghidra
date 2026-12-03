"""
데이터 확장 모듈 (Data Expansion)

기존 주석 데이터를 기반으로 더 많은 합성 데이터를 생성합니다.
7개 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)의 패턴을
언어별로 확장하여 학습 데이터량을 증가시킵니다.

실행 방법:
    python data_expansion.py
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_DATA_DIR = Path(__file__).resolve().parent

VARIABLE_TYPES_KO = ("시간", "장소", "행위자", "목적", "수단", "조건", "결과")
VARIABLE_TYPES_EN = ("time", "place", "actor", "purpose", "means", "condition", "result")

LANGUAGE_CODES = {
    "ko": "Korean",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ru": "Russian",
}

VARIABLE_MAP = {
    "ko": VARIABLE_TYPES_KO,
    "en": VARIABLE_TYPES_EN,
    "zh": ("时间", "地点", "行위자", "目的", "手段", "条件", "결과"),
    "ja": ("時間", "場所", "行動者", "目的", "手段", "条件", "結果"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "результат"),
}


@dataclass
class ExpansionConfig:
    """데이터 확장 설정."""
    target_count_per_lang: int = 50  # 언어별 목표 개수
    existing_data_dir: Path = _DATA_DIR / "annotated"
    output_dir: Path = _DATA_DIR / "expanded"
    seed: int = 42


@dataclass
class ExpansionPattern:
    """확장 패턴 (템플릿 기반)."""
    language: str
    text_template: str
    variable_values: dict  # {변수명: [값 리스트]}
    variable_types: dict   # {변수명: extractive/abstractive/not_mentioned}


# ---------------------------------------------------------------------------
# 언어별 확장 패턴 (템플릿)
# ---------------------------------------------------------------------------


def get_korean_patterns() -> list[ExpansionPattern]:
    """한국어 확장 패턴."""
    return [
        ExpansionPattern(
            language="ko",
            text_template="{시간}에 {행위자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
            variable_values={
                "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후"],
                "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님"],
                "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페"],
                "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차"],
                "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서"],
            },
            variable_types={
                "시간": "extractive",
                "장소": "extractive",
                "행위자": "extractive",
                "목적": "abstractive",
                "수단": "extractive",
                "조건": "not_mentioned",
                "결과": "abstractive",
            },
        ),
        ExpansionPattern(
            language="ko",
            text_template="{행위자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
            variable_values={
                "행위자": ["소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생"],
                "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일"],
                "장소": ["병원", "학교", "집", "공원", "거리"],
                "목적": ["치료", "교육", "구조", "도움", "보호"],
                "결과": ["성공했다", "실패했다", "완료했다", "포기했다"],
            },
            variable_types={
                "시간": "not_mentioned",
                "장소": "extractive",
                "행위자": "extractive",
                "목적": "abstractive",
                "수단": "not_mentioned",
                "조건": "extractive",
                "결과": "abstractive",
            },
        ),
        ExpansionPattern(
            language="ko",
            text_template="{행위자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
            variable_values={
                "행위자": ["엔지니어", "디자이너", "개발자", "연구원", "분석가"],
                "장소": ["사무실", "실험실", "스튜디오", "현장", "현장"],
                "수단": ["컴퓨터", "도구", "장비", "소프트웨어", "기계"],
                "목적": ["개발", "설계", "분석", "제조", "테스트"],
                "결과": ["완료했다", "성공했다", "제출했다", "발표했다"],
            },
            variable_types={
                "시간": "not_mentioned",
                "장소": "extractive",
                "행위자": "extractive",
                "목적": "abstractive",
                "수단": "extractive",
                "조건": "not_mentioned",
                "결과": "abstractive",
            },
        ),
    ]


def get_english_patterns() -> list[ExpansionPattern]:
    """영어 확장 패턴."""
    return [
        ExpansionPattern(
            language="en",
            text_template="{actor} went to {place} by {means} for {purpose} at {time}.",
            variable_values={
                "time": ["yesterday", "today", "tomorrow", "last week", "this morning"],
                "actor": ["John", "Sarah", "Mike", "Emma", "David", "Lisa"],
                "place": ["school", "library", "park", "office", "market", "home"],
                "means": ["bus", "train", "bicycle", "car", "walk"],
                "purpose": ["study", "shopping", "meeting", "rest", "lunch"],
            },
            variable_types={
                "time": "extractive",
                "place": "extractive",
                "actor": "extractive",
                "purpose": "abstractive",
                "means": "extractive",
                "condition": "not_mentioned",
                "result": "abstractive",
            },
        ),
        ExpansionPattern(
            language="en",
            text_template="{actor} {result} {purpose} at {place} under {condition}.",
            variable_values={
                "actor": ["firefighter", "doctor", "police", "teacher", "parent"],
                "result": ["rescued", "helped", "taught", "saved", "protected"],
                "purpose": ["to save", "to help", "to teach", "to protect"],
                "place": ["hospital", "school", "street", "home"],
                "condition": ["rainy day", "emergency", "busy time"],
            },
            variable_types={
                "time": "not_mentioned",
                "place": "extractive",
                "actor": "extractive",
                "purpose": "abstractive",
                "means": "not_mentioned",
                "condition": "extractive",
                "result": "abstractive",
            },
        ),
    ]


def get_chinese_patterns() -> list[ExpansionPattern]:
    """중국어 확장 패턴."""
    return [
        ExpansionPattern(
            language="zh",
            text_template="{时间}，{行위자}在{장소}进行了{목적}。",
            variable_values={
                "时间": ["昨天", "今天", "明天", "上周", "本周末", "上午", "下午"],
                "行위자": ["小明", "小红", "老师", "医生", "警察"],
                "장소": ["学校", "图书馆", "公园", "超市", "公司"],
                "목적": ["学习", "运动", "购物", "会议", "休息"],
            },
            variable_types={
                "时间": "extractive",
                "장소": "extractive",
                "행위자": "extractive",
                "목적": "abstractive",
                "수단": "not_mentioned",
                "조건": "not_mentioned",
                "결과": "abstractive",
            },
        ),
    ]


def get_japanese_patterns() -> list[ExpansionPattern]:
    """일본어 확장 패턴."""
    return [
        ExpansionPattern(
            language="ja",
            text_template="{時間}に{行動者}が{場所}で{目的}をした。",
            variable_values={
                "時間": ["昨日", "今日", "明日", "先週", "今週末", "午前", "午後"],
                "行動者": ["ジミン", "ミンス", "先生", "医者", "警察"],
                "場所": ["学校", "図書館", "公園", "市場", "会社"],
                "目的": ["勉強", "運動", "買い物", "会議", "休息"],
            },
            variable_types={
                "時間": "extractive",
                "場所": "extractive",
                "행동자": "extractive",
                "목적": "abstractive",
                "수단": "not_mentioned",
                "조건": "not_mentioned",
                "결과": "abstractive",
            },
        ),
    ]


def get_russian_patterns() -> list[ExpansionPattern]:
    """러시아어 확장 패턴."""
    return [
        ExpansionPattern(
            language="ru",
            text_template="{время} {актер} пошел в {место} для {цель}.",
            variable_values={
                "время": ["Вчера", "Сегодня", "Завтра", "На прошлой неделе"],
                "актер": ["Чжомин", "Мини", "Учитель", "Врач", "Полиция"],
                "место": ["школу", "библиотеку", "парк", "рынок", "офис"],
                "цель": ["учиться", "отдыхать", "встречаться", "работать"],
            },
            variable_types={
                "время": "extractive",
                "место": "extractive",
                "актер": "extractive",
                "цель": "abstractive",
                "средство": "not_mentioned",
                "условие": "not_mentioned",
                "результат": "abstractive",
            },
        ),
    ]


def get_all_patterns() -> dict[str, list[ExpansionPattern]]:
    """모든 언어 패턴을 반환합니다."""
    return {
        "ko": get_korean_patterns(),
        "en": get_english_patterns(),
        "zh": get_chinese_patterns(),
        "ja": get_japanese_patterns(),
        "ru": get_russian_patterns(),
    }


# ---------------------------------------------------------------------------
# 데이터 생성기
# ---------------------------------------------------------------------------


class DataExpander:
    """
    주석 데이터 확장기.

    템플릿 기반으로 기존 데이터를 확장하여 더 많은 학습 데이터를 생성합니다.
    """

    def __init__(self, config: Optional[ExpansionConfig] = None) -> None:
        self.config = config or ExpansionConfig()
        self.patterns = get_all_patterns()
        self.rng = random.Random(self.config.seed)

        # 출력 디렉토리 생성
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def expand(
        self,
        language: str,
        existing_data: Optional[list[dict]] = None,
    ) -> list[dict]:
        """
        특정 언어의 데이터를 확장합니다.

        Args:
            language: 언어 코드 ('ko', 'en', 'zh', 'ja', 'ru')
            existing_data: 기존 데이터 (중복 방지용)

        Returns:
            확장된 데이터 리스트
        """
        patterns = self.patterns.get(language, [])
        if not patterns:
            print(f"⚠️ {language} 패턴이 없습니다.")
            return []

        var_names = VARIABLE_MAP.get(language, VARIABLE_TYPES_KO)
        existing_texts = set()
        if existing_data:
            existing_texts = {item.get("text", "") for item in existing_data}

        expanded = []
        item_counter = 1

        # 목표 개수에 도달할 때까지 패턴 순환 (최대 반복 제한)
        max_iterations = self.config.target_count_per_lang * 10
        iteration = 0

        while len(expanded) < self.config.target_count_per_lang and iteration < max_iterations:
            iteration += 1
            pattern = self.rng.choice(patterns)

            # 변수 값 선택
            selected_values = {}
            for vt in var_names:
                values = pattern.variable_values.get(vt, [])
                if values:
                    selected_values[vt] = self.rng.choice(values)
                else:
                    selected_values[vt] = None

            # 텍스트 생성
            text = pattern.text_template
            for vt in var_names:
                val = selected_values.get(vt)
                if val is not None:
                    text = text.replace("{" + vt + "}", str(val))

            # 중복 체크
            if text in existing_texts:
                continue

            # 어노테이션 생성
            annotation = {}
            for vt in var_names:
                val = selected_values.get(vt)
                var_type = pattern.variable_types.get(vt, "not_mentioned")

                if val is not None and var_type != "not_mentioned":
                    annotation[vt] = {
                        "value": val,
                        "type": var_type,
                        "confidence": "HIGH" if var_type == "extractive" else "MEDIUM",
                        "reason": f"{language} 패턴 기반 생성",
                    }
                else:
                    annotation[vt] = {
                        "value": None,
                        "type": "not_mentioned",
                        "confidence": None,
                        "reason": "템플릿에서 해당 변수 없음",
                    }

            item_id = f"{language}_expanded_{item_counter:04d}"
            expanded.append({
                "item_id": item_id,
                "text": text,
                "language": language,
                "variables": annotation,
                "source": "synthetic_expansion",
                "annotated_by": "data_expander_v1",
                "annotated_at": datetime.now().isoformat(),
            })

            existing_texts.add(text)
            item_counter += 1

        if len(expanded) < self.config.target_count_per_lang:
            print(f"  ⚠️ {language}: 목표 {self.config.target_count_per_lang}개 중 {len(expanded)}개만 생성 (조합 한계)")

        print(f"  {language.upper()}: {len(expanded)}개 확장 데이터 생성")
        return expanded

    def expand_all(
        self,
        existing_data_by_lang: Optional[dict[str, list[dict]]] = None,
    ) -> dict[str, list[dict]]:
        """
        모든 언어의 데이터를 확장합니다.
        """
        all_expanded = {}
        for lang in ("ko", "en", "zh", "ja", "ru"):
            existing = existing_data_by_lang.get(lang, []) if existing_data_by_lang else []
            expanded = self.expand(lang, existing)
            all_expanded[lang] = expanded
        return all_expanded

    def save_expanded_data(
        self,
        expanded_data: dict[str, list[dict]],
    ) -> None:
        """확장된 데이터를 JSONL 파일로 저장합니다."""
        for lang, items in expanded_data.items():
            file_path = self.config.output_dir / f"{lang}_expanded.jsonl"
            with open(file_path, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"✅ 저장: {file_path} ({len(items)} 항목)")


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def expand_annotated_data(
    target_count_per_lang: int = 50,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """
    주석 데이터를 확장하는 편의 함수.

    Args:
        target_count_per_lang: 언어별 목표 개수
        seed: 랜덤 시드

    Returns:
        {언어: [데이터 리스트]}
    """
    config = ExpansionConfig(
        target_count_per_lang=target_count_per_lang,
        seed=seed,
    )
    expander = DataExpander(config=config)

    # 기존 데이터 로드
    existing_by_lang = {}
    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = config.existing_data_dir / f"{lang}_annotated.jsonl"
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                items = [json.loads(line) for line in f if line.strip()]
            existing_by_lang[lang] = items
        else:
            existing_by_lang[lang] = []

    # 확장 실행
    expanded = expander.expand_all(existing_by_lang)

    # 저장
    expander.save_expanded_data(expanded)

    # 통계 출력
    total = sum(len(items) for items in expanded.values())
    print("\n" + "=" * 60)
    print("데이터 확장 완료")
    print("=" * 60)
    for lang, items in expanded.items():
        print(f"  {lang.upper()}: {len(items)}개")
    print(f"  총계: {total}개")
    print("=" * 60)

    return expanded


if __name__ == "__main__":
    print("=" * 60)
    print("데이터 확장 모듈 테스트")
    print("=" * 60)

    expanded = expand_annotated_data(target_count_per_lang=50, seed=42)

    # 첫 번째 확장 데이터 예시 출력
    print("\n--- 확장 데이터 예시 (한국어) ---")
    for item in expanded["ko"][:3]:
        print(f"  ID: {item['item_id']}")
        print(f"  텍스트: {item['text']}")
        print(f"  변수: {list(item['variables'].keys())}")
        print()

    print("✅ 데이터 확장 모듈 테스트 완료!")
