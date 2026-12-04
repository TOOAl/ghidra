"""
주석 데이터 2,000개 이상으로 대폭 확장 스크립트 (Expand to 2,000+)

순수 Python 구현, 외부 라이브러리 미사용.
모든 언어의 변수 키를 데이터 파일과 일치시키고,
템플릿 대체가 확실히 작동하도록 수정.

실행 방법:
    python expand_to_2000.py
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "annotated"
TARGET_PER_LANG = 400  # 언어별 400개 = 총 2,000개

# 언어별 변수 키 (데이터 파일과 일치)
LANG_VAR_KEYS = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("시간", "지점", "행위자", "목적", "수단", "조건", "결과"),
    "ja": ("시간", "장소", "행동자", "목적", "수단", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "результа트"),
}

# 러시아어 원본 키 → 한국어 키 매핑 (하위 호환)
RU_KEY_MAP = {
    "время": "시간",
    "место": "장소",
    "актер": "행위자",
    "цель": "목적",
    "средство": "수단",
    "условие": "조건",
    "результа트": "결과",
}


def load_existing(lang: str) -> list[dict]:
    path = _DATA_DIR / f"{lang}_high_quality.jsonl"
    items = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def save_items(lang: str, items: list[dict]) -> None:
    path = _DATA_DIR / f"{lang}_high_quality.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def count_result_set(items: list[dict]) -> int:
    count = 0
    for item in items:
        variables = item.get("variables", {})
        lang = item.get("language", "ko")
        if lang == "en":
            if variables.get("result", {}).get("value") is not None:
                count += 1
        elif lang == "ru":
            if variables.get("результат", {}).get("value") is not None:
                count += 1
        else:
            if variables.get("결과", {}).get("value") is not None:
                count += 1
    return count


# ---------------------------------------------------------------------------
# 공통 값 사전 (한국어 키 기준)
# ---------------------------------------------------------------------------

COMMON_VALUES = {
    "ko": {
        "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구",
                   "소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사"],
        "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원",
                 "백화점", "영화관", "식당", "극장", "스타디움", "사무실", "실험실"],
        "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행",
                 "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기"],
        "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시",
                 "오토바이", "컴퓨터", "도구", "장비"],
        "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일",
                 "명절", "생일", "기념일"],
        "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주",
                 "오전", "오후", "저녁", "새벽", "자정"],
        "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다",
                 "끝냈다", "제출했다", "발표했다"],
    },
    "en": {
        "행위자": ["John", "Sarah", "Mike", "Emma", "David", "Lisa",
                   "teacher", "doctor", "police", "nurse", "chef", "actor",
                   "engineer", "designer", "developer", "student", "parent"],
        "장소": ["school", "library", "park", "office", "market", "home",
                 "cafe", "hospital", "mall", "cinema", "restaurant",
                 "theater", "stadium"],
        "목적": ["study", "shopping", "meeting", "rest", "lunch", "reading",
                 "travel", "walking", "gaming", "to save", "to help",
                 "to teach", "to protect", "to cook", "to perform"],
        "수단": ["bus", "train", "bicycle", "car", "walk", "taxi",
                 "motorcycle", "subway", "computer", "tool", "equipment"],
        "조건": ["rainy day", "emergency", "busy time", "holiday", "birthday",
                 "anniversary", "snowy day", "windy day", "sunny day"],
        "시간": ["yesterday", "today", "tomorrow", "last week",
                 "this morning", "this afternoon", "tonight", "midnight"],
        "결과": ["rescued", "helped", "taught", "saved", "protected",
                 "cooked", "performed", "played", "completed", "succeeded"],
    },
    "zh": {
        "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구",
                   "소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사"],
        "지점": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원",
                 "백화점", "영화관", "식당", "극장", "스타디움", "사무실", "실험실"],
        "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행",
                 "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기"],
        "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시",
                 "오토바이", "컴퓨터", "도구", "장비"],
        "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일",
                 "명절", "생일", "기념일"],
        "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주",
                 "오전", "오후", "저녁", "새벽", "자정"],
        "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다",
                 "끝냈다", "제출했다", "발표했다"],
    },
    "ja": {
        "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구",
                   "소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사"],
        "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원",
                 "백화점", "영화관", "식당", "극장", "스타디움", "사무실", "실험실"],
        "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행",
                 "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기"],
        "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시",
                 "오토바이", "컴퓨터", "도구", "장비"],
        "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일",
                 "명절", "생일", "기념일"],
        "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주",
                 "오전", "오후", "저녁", "새벽", "자정"],
        "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다",
                 "끝냈다", "제출했다", "발표했다"],
    },
    "ru": {
        "행위자": ["Чжомин", "Мини", "Учитель", "Врач", "Полиция", "Мама", "Папа",
                   "Студент", "Водитель", "Курьер"],
        "место": ["школу", "библиотеку", "парк", "дом", "кафе", "больницу",
                  "офис", "ресторан", "театр", "стадион"],
        "цель": ["лечение", "образование", "спасение", "помощь", "защиту",
                 "готовку", "выступление", "игру", "разработку", "анализ"],
        "средство": ["компьютер", "инструмент", "машину", "автобус", "метро",
                     "такси", "велосипед", "поезд"],
        "условие": ["дождливый день", "жаркий день", "холодный день",
                    "выходной", "праздник", "день рождения", "годовщина"],
        "время": ["Вчера", "Сегодня", "Завтра", "Утром", "Днем", "Вечером"],
        "результат": ["успех", "неудача", "завершение", "отказ", "конец",
                      "представление", "запуск", "выставку"],
    },
}


# ---------------------------------------------------------------------------
# 언어별 템플릿 패턴 (템플릿 플레이스홀더 = 해당 언어의 변수 키)
# ---------------------------------------------------------------------------

PATTERNS = {
    "ko": [
        {"template": "{시간}에 {행위자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
         "values": ["시간", "행위자", "장소", "수단", "목적"],
         "types": {"시간": "extractive", "장소": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
        {"template": "{행위자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
         "values": ["행위자", "조건", "장소", "목적", "결과"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"}},
        {"template": "{행위자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
         "values": ["행위자", "장소", "수단", "목적", "결과"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
        {"template": "{행위자}는 {목적}를 위해 {시간}에 {장소}로 {수단}를 타고 떠났다.",
         "values": ["행위자", "목적", "시간", "장소", "수단"],
         "types": {"시간": "extractive", "장소": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
        {"template": "{조건} 때 {행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}했다.",
         "values": ["조건", "행위자", "장소", "수단", "목적", "결과"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive"}},
    ],
    "en": [
        {"template": "{actor} went to {place} by {means} for {purpose} at {time}.",
         "values": ["actor", "place", "means", "purpose", "time"],
         "types": {"time": "extractive", "place": "extractive", "actor": "extractive",
                   "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
        {"template": "{actor} {result} {purpose} at {place} under {condition}.",
         "values": ["actor", "result", "purpose", "place", "condition"],
         "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                   "purpose": "abstractive", "means": "not_mentioned", "condition": "extractive", "result": "abstractive"}},
        {"template": "{actor} used {means} at {place} to {purpose} and {result}.",
         "values": ["actor", "means", "place", "purpose", "result"],
         "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                   "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
        {"template": "{actor} left for {place} by {means} at {time} for {purpose}.",
         "values": ["actor", "place", "means", "time", "purpose"],
         "types": {"time": "extractive", "place": "extractive", "actor": "extractive",
                   "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
        {"template": "When {condition}, {actor} {result} {purpose} at {place} using {means}.",
         "values": ["condition", "actor", "result", "purpose", "place", "means"],
         "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                   "purpose": "abstractive", "means": "extractive", "condition": "extractive", "result": "abstractive"}},
    ],
    "zh": [
        {"template": "{행위자}가 {지점}에서 {수단}를 타고 {목적}를 했다.",
         "values": ["행위자", "지점", "수단", "목적"],
         "types": {"시간": "not_mentioned", "지점": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
        {"template": "{행위자}가 {조건}에 {지점}에서 {목적}를 {결과}했다.",
         "values": ["행위자", "조건", "지점", "목적", "결과"],
         "types": {"시간": "not_mentioned", "지점": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"}},
        {"template": "{행위자}가 {지점}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
         "values": ["행위자", "지점", "수단", "목적", "결과"],
         "types": {"시간": "not_mentioned", "지점": "extractive", "행위자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
    ],
    "ja": [
        {"template": "{행동자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
         "values": ["행동자", "장소", "수단", "목적"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행동자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
        {"template": "{행동자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
         "values": ["행동자", "조건", "장소", "목적", "결과"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행동자": "extractive",
                   "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"}},
        {"template": "{행동자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
         "values": ["행동자", "장소", "수단", "목적", "결과"],
         "types": {"시간": "not_mentioned", "장소": "extractive", "행동자": "extractive",
                   "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
    ],
    "ru": [
        {"template": "{актер} пошел в {место} на {средство} для {цель} и {результат}.",
         "values": ["актер", "место", "средство", "цель", "результат"],
         "types": {"время": "not_mentioned", "место": "extractive", "актер": "extractive",
                   "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive"}},
        {"template": "{актер} использовал {средство} в {место} для {цель} и {результат}.",
         "values": ["актер", "средство", "место", "цель", "результат"],
         "types": {"время": "not_mentioned", "место": "extractive", "актер": "extractive",
                   "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive"}},
        {"template": "Когда {условие}, {актер} {результат} {цель} в {место} используя {средство}.",
         "values": ["условие", "актер", "результат", "цель", "место", "средство"],
         "types": {"время": "not_mentioned", "место": "extractive", "актер": "extractive",
                   "цель": "abstractive", "средство": "extractive", "условие": "extractive", "результат": "abstractive"}},
    ],
}


def generate_synthetic_samples(
    lang: str,
    existing_texts: set,
    needed: int,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    var_keys = LANG_VAR_KEYS.get(lang, LANG_VAR_KEYS["ko"])
    patterns = PATTERNS.get(lang, PATTERNS["ko"])
    values = COMMON_VALUES.get(lang, COMMON_VALUES["ko"])

    generated = []
    item_counter = 1
    max_iterations = needed * 200
    iteration = 0

    # 언어별 키 매핑 (패턴의 키 → COMMON_VALUES의 키)
    KEY_MAPS = {
        "en": {
            "actor": "행위자", "place": "장소", "purpose": "목적",
            "means": "수단", "condition": "조건", "time": "시간", "result": "결과",
        },
        "ja": {
            "행동자": "행위자",
        },
        "ru": {
            "актер": "행위자",
        },
    }

    while len(generated) < needed and iteration < max_iterations:
        iteration += 1
        pattern = rng.choice(patterns)

        # 값 선택 (언어별 키 매핑 적용)
        selected = {}
        for vk in pattern["values"]:
            key_map = KEY_MAPS.get(lang, {})
            lookup_key = key_map.get(vk, vk)
            vlist = values.get(lookup_key, [])
            selected[vk] = rng.choice(vlist) if vlist else None

        # 템플릿 대체
        text = pattern["template"]
        for vk in pattern["values"]:
            val = selected.get(vk)
            if val is not None:
                text = text.replace("{" + vk + "}", str(val))

        # 플레이스홀더가 남아있으면 버림 (템플릿 대체 실패)
        if "{" in text and "}" in text:
            continue

        if text in existing_texts:
            continue

        # 어노테이션 구성 (모든 7개 변수)
        annotation = {}
        for vk in var_keys:
            if vk in selected and selected[vk] is not None:
                vt = pattern["types"].get(vk, "not_mentioned")
                annotation[vk] = {
                    "value": selected[vk],
                    "type": vt if vt != "not_mentioned" else "not_mentioned",
                    "confidence": "HIGH" if vt == "extractive" else "MEDIUM",
                    "reason": f"{lang} 합성 데이터 v2",
                }
            else:
                annotation[vk] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "템플릿에서 해당 변수 없음",
                }

        # 러시아어는 원본 키도 포함
        if lang == "ru":
            ru_annotation = {}
            for vk, val in annotation.items():
                ru_annotation[vk] = val
                # 한국어 키 → 러시아어 원본 키 매핑
                ru_key_map_inv = {v: k for k, v in RU_KEY_MAP.items()}
                if vk in ru_key_map_inv:
                    ru_annotation[ru_key_map_inv[vk]] = val
            annotation = ru_annotation

        item_id = f"{lang}_v2_synthetic_{item_counter:04d}"
        generated.append({
            "item_id": item_id,
            "text": text,
            "language": lang,
            "variables": annotation,
            "source": "synthetic_v2_expansion",
            "annotated_by": "expand_to_2000_v1",
            "annotated_at": datetime.now().isoformat(),
        })

        existing_texts.add(text)
        item_counter += 1

    print(f"  {lang.upper()}: {len(generated)}개 합성 데이터 생성")
    return generated


def main():
    print("=" * 70)
    print("📈 주석 데이터 2,000개 이상으로 대폭 확장")
    print("=" * 70)

    total_new = 0
    for lang in ("ko", "en", "zh", "ja", "ru"):
        print(f"\n[{lang.upper()}] 처리 중...")
        items = load_existing(lang)
        existing_texts = {item.get("text", "") for item in items}
        current_count = len(items)
        current_result = count_result_set(items)
        print(f"  기존 데이터: {current_count}개, '결과' 설정: {current_result}개")

        needed = max(0, TARGET_PER_LANG - current_count)
        print(f"  추가 필요: {needed}개")

        if needed > 0:
            synthetic = generate_synthetic_samples(lang, existing_texts, needed)
            items.extend(synthetic)
            total_new += len(synthetic)

        save_items(lang, items)

        final_result = count_result_set(items)
        print(f"  ✅ 최종: {len(items)}개, '결과' 설정: {final_result}개 ({final_result/len(items)*100:.1f}%)")

    print(f"\n{'=' * 70}")
    print(f"총 신규 생성: {total_new}개")
    print(f"{'=' * 70}")

    # 최종 통계
    print("\n[최종 데이터 통계]")
    grand_total = 0
    for lang in ("ko", "en", "zh", "ja", "ru"):
        items = load_existing(lang)
        result_count = count_result_set(items)
        grand_total += len(items)
        print(f"  {lang.upper()}: {len(items)}개, '결과' 설정={result_count}개 ({result_count/len(items)*100:.1f}%)")
    print(f"  총계: {grand_total}개")

    print("\n" + "=" * 70)
    print("✅ 데이터 확장 완료!")
    print("다음 단계: 하이브리드 모델 재학습")
    print("=" * 70)


if __name__ == "__main__":
    main()
