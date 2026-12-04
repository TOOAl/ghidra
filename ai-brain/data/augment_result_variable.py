"""
"결과" 변수 데이터 보강 스크립트 (Augment Result Variable Data)

러시아어 등 "결과" 변수가 부족한 언어의 데이터를 추가하고,
변수 키 불일치 문제를 수정합니다.

실행 방법:
    python augment_result_variable.py
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "annotated"

# 언어별 목표: 각 언어당 "결과" 변수 설정 샘플 수를 최소 80개로
TARGET_RESULT_SET_PER_LANG = 80

# 언어별 변수명 (결과 변수 키)
RESULT_KEYS = {
    "ko": "결과",
    "en": "result",
    "zh": "결과",   # 고품질 데이터에서 사용 중인 키
    "ja": "결과",   # 고품질 데이터에서 사용 중인 키
    "ru": "결과",   # LANG_VAR_NAMES와 일치하도록 한국어 키 사용 (데이터에도 추가)
}

# 러시아어 기존 키 → 한국어 키 매핑 (데이터 보정용)
RU_KEY_MAP = {
    "результа트": "결과",
    "время": "시간",
    "место": "장소",
    "актер": "행위자",
    "цель": "목적",
    "средство": "수단",
    "условие": "조건",
}


def load_high_quality(lang: str) -> list[dict]:
    """고품질 주석 데이터를 로드합니다."""
    path = _DATA_DIR / f"{lang}_high_quality.jsonl"
    items = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def fix_ru_keys(item: dict) -> dict:
    """러시아어 항목의 변수 키를 한국어 키로 통일합니다."""
    if item.get("language") != "ru":
        return item

    new_vars = {}
    for key, val in item.get("variables", {}).items():
        new_key = RU_KEY_MAP.get(key, key)
        new_vars[new_key] = val
    item["variables"] = new_vars
    return item


def count_result_set(items: list[dict], lang: str) -> int:
    """결과 변수가 설정된 샘플 수를 반환합니다."""
    result_key = RESULT_KEYS[lang]
    count = 0
    for item in items:
        val = item.get("variables", {}).get(result_key, {}).get("value")
        if val is not None:
            count += 1
    return count


def generate_result_samples(
    lang: str,
    existing_texts: set,
    needed: int,
    seed: int = 42,
) -> list[dict]:
    """
    "결과" 변수가 포함된 합성 샘플을 생성합니다.
    """
    rng = random.Random(seed)
    result_key = RESULT_KEYS[lang]

    # 언어별 결과 표현 템플릿
    templates = {
        "ko": [
            "{행위자}가 {장소}에서 {목적}를 {결과}했다.",
            "{행위자}가 {수단}로 {장소}에 가서 {목적}를 {결과}했다.",
            "{조건} 때 {행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}했다.",
            "{행위자}는 {목적}를 위해 {시간}에 {장소}로 {수단}를 타고 떠났다.",
            "{장소}에서 {행위자}가 {수단}를 들고 {목적}를 {결과}했다.",
            "{행위자}가 {수단}를 통해 {목적}를 {장소}에서 {결과}했다.",
        ],
        "en": [
            "{actor} {result} {purpose} at {place} under {condition}.",
            "{actor} used {means} at {place} to {purpose} and {result}.",
            "{actor} went to {place} by {means} for {purpose} and {result}.",
            "{actor} left for {place} by {means} at {time} for {purpose}.",
            "{actor} {result} {purpose} at {place} with {means}.",
            "{actor} {result} {purpose} at {place} through {means}.",
        ],
        "zh": [
            "{행위자}가{장소}에서{목적}를{결과}했다。",
            "{행위자}가{수단}를 사용하여{장소}에서{목적}를{결과}했다。",
            "{조건} 때{행위자}가{장소}에서{수단}를 이용해{목적}를{결과}했다。",
            "{장소}에서{행위자}가{수단}를 들고{목적}를{결과}했다。",
            "{행위자}가{수단}를 통해{목적}를{장소}에서{결과}했다。",
        ],
        "ja": [
            "{행동자}가{조건}에{場所}에서{目的}を{결과}했다。",
            "{행동자}가{수단}을 사용하여{場所}에서{目的}を{결과}했다。",
            "{場所}에서{행동자}가{수단}を持って{目的}を{결과}했다。",
            "{행동자}가{수단}を通じて{目的}を{場所}で{결과}했다。",
        ],
        "ru": [
            "{актер} пошел в {место} при {условие} для {цель} и {результат}.",
            "{актер} использовал {средство} в {место} для {цель} и {результат}.",
            "{актер} пошел в {место} на {средство} для {цель} и {результат}.",
            "Когда {условие}, {актер} {результат} {цель} в {место} используя {средство}.",
            "{актер} отправился в {место} на {средство} в {время} для {цель}.",
        ],
    }

    # 언어별 값 사전 (결과 변수 포함)
    # 모든 언어에서 한국어 변수명 키를 사용 (LANG_VAR_NAMES와 일치)
    value_dicts = {
        "ko": {
            "행위자": ["소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사", "요리사", "배우", "엔지니어", "디자이너", "개발자", "연구원"],
            "장소": ["병원", "학교", "집", "공원", "거리", "식당", "극장", "스타디움", "사무실", "실험실"],
            "목적": ["치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기", "개발", "설계"],
            "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시", "컴퓨터", "도구", "장비"],
            "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일", "명절", "생일", "기념일"],
            "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후", "저녁"],
            "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다", "끝냈다", "제출했다", "발표했다"],
        },
        "en": {
            "행위자": ["firefighter", "doctor", "police", "teacher", "parent", "nurse", "chef", "actor", "engineer", "designer"],
            "장소": ["hospital", "school", "street", "home", "restaurant", "theater", "stadium", "office", "laboratory", "studio"],
            "목적": ["to save", "to help", "to teach", "to protect", "to cook", "to perform", "to play", "to develop", "to design", "to analyze"],
            "수단": ["bus", "train", "bicycle", "car", "walk", "taxi", "motorcycle", "computer", "tool", "equipment"],
            "조건": ["rainy day", "emergency", "busy time", "holiday", "birthday", "anniversary", "sunny day", "cloudy day"],
            "시간": ["yesterday", "today", "tomorrow", "last week", "this morning", "this afternoon", "tonight", "midnight"],
            "결과": ["rescued", "helped", "taught", "saved", "protected", "cooked", "performed", "played", "completed", "succeeded"],
        },
        "zh": {
            "행위자": ["消防员", "医生", "警察", "妈妈", "爸爸", "孩子", "学生", "护士", "厨师", "演员"],
            "장소": ["医院", "학교", "家", "공원", "街道", "餐厅", "剧院", "体育场"],
            "목적": ["治疗", "교육", "救援", "도움", "보호", "烹饪", "表演", "比赛"],
            "수단": ["电脑", "도구", "设备", "도보", "汽车", "기차", "택시", "机器"],
            "조건": ["下雨天", "炎热天", "寒冷天", "忙碌天", "假期", "节日", "生日", "纪念日"],
            "결과": ["成功了", "失败了", "完成了", "放弃了", "结束了", "提交了", "发表了"],
        },
        "ja": {
            "행위자": ["消防士", "医者", "警察", "ママ", "パパ", "子供", "学生", "看護師", "シェフ", "俳優"],
            "장소": ["병원", "학교", "집", "공원", "通り", "レストラン", "劇場", "スタジアム"],
            "목적": ["治療", "교육", "救助", "도움", "보호", "料理", "公演", "試合"],
            "수단": ["コンピュータ", "道具", "機器", "徒歩", "車", "電車", "タクシー", "機械"],
            "조건": ["雨の日", "暑い日", "寒い日", "忙しい日", "休日", "祝日", "誕生日", "기념일"],
            "결과": ["成功した", "失敗した", "완료했다", "あきらめた", "終わった", "提出した", "発表した"],
        },
        "ru": {
            "행위자": ["пожарный", "врач", "полиция", "мама", "папа", "ребенок", "студент", "медсестра", "повар", "актер"],
            "장소": ["больницу", "школу", "дом", "парк", "улицу", "ресторан", "театр", "стадион"],
            "목적": ["лечение", "образование", "спасение", "помощь", "защиту", "готовку", "выступление", "игру"],
            "수단": ["компьютер", "инструмент", "оборудование", "пешком", "машину", "поезд", "такси", "машина"],
            "조건": ["дождливый день", "жаркий день", "холодный день", "загруженный день", "выходной", "праздник", "день рождения", "годовщина"],
            "결과": ["успех", "неудача", "завершение", "отказ", "конец", "представление", "запуск", "выставку"],
        },
    }

    generated = []
    item_counter = 1
    max_iterations = needed * 30
    iteration = 0

    while len(generated) < needed and iteration < max_iterations:
        iteration += 1
        template = rng.choice(templates.get(lang, templates["ko"]))
        values = value_dicts.get(lang, value_dicts["ko"])

        selected = {}
        for vt in values:
            selected[vt] = rng.choice(values[vt])

        # 템플릿에 값 대입
        text = template
        for vt, val in selected.items():
            text = text.replace("{" + vt + "}", str(val))

        if text in existing_texts:
            continue

        # 어노테이션 구성
        annotation = {}
        all_vars = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
        if lang == "en":
            all_vars = ["time", "place", "actor", "purpose", "means", "condition", "result"]
        elif lang == "ru":
            all_vars = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

        for vt in all_vars:
            if vt in selected:
                annotation[vt] = {
                    "value": selected[vt],
                    "type": "abstractive" if vt in ("목적", "결과", "result", "цель", "результа트") else "extractive",
                    "confidence": "MEDIUM" if vt in ("목적", "결과", "result", "цель", "результа트") else "HIGH",
                    "reason": f"{lang} 결과 변수 보강 합성 데이터",
                }
            else:
                annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "템플릿에서 해당 변수 없음",
                }

        # 러시아어는 한국어 키 + 원본 러시아어 키 모두 포함 (하위 호환성)
        if lang == "ru":
            ru_annotation = {}
            ru_key_map = {
                "결과": "результа트",
                "시간": "время",
                "장소": "место",
                "행위자": "актер",
                "목적": "цель",
                "수단": "средство",
                "조건": "условие",
            }
            for vt, val in annotation.items():
                ru_annotation[vt] = val  # 한국어 키 (모델과 일치)
                if vt in ru_key_map:
                    ru_annotation[ru_key_map[vt]] = val  # 원본 러시아어 키 (하위 호환)
            annotation = ru_annotation

        item_id = f"{lang}_result_aug_{item_counter:04d}"
        generated.append({
            "item_id": item_id,
            "text": text,
            "language": lang,
            "variables": annotation,
            "source": "result_augmentation_v1",
            "annotated_by": "result_augment_v1",
            "annotated_at": datetime.now().isoformat(),
        })

        existing_texts.add(text)
        item_counter += 1

    print(f"  {lang.upper()}: {len(generated)}개 '결과' 변수 보강 샘플 생성")
    return generated


def main():
    print("=" * 70)
    print("📈 '결과' 변수 데이터 보강 (Augment Result Variable)")
    print("=" * 70)

    # 1. 기존 데이터 로드 및 키 보정
    print("\n[1단계] 기존 고품질 주석 데이터 로드 및 키 보정")
    print("-" * 70)

    all_data = {}
    for lang in ("ko", "en", "zh", "ja", "ru"):
        items = load_high_quality(lang)
        # 러시아어 키 보정
        if lang == "ru":
            items = [fix_ru_keys(item) for item in items]
        result_count = count_result_set(items, lang)
        print(f"  {lang.upper()}: {len(items)}개 샘플, '결과' 설정={result_count}개")
        all_data[lang] = items

    # 2. 보강 필요 수량 계산
    print("\n[2단계] 보강 필요 수량 계산")
    print("-" * 70)

    new_data = {}
    for lang, items in all_data.items():
        existing_texts = {item.get("text", "") for item in items}
        current_result = count_result_set(items, lang)
        needed = max(0, TARGET_RESULT_SET_PER_LANG - current_result)
        print(f"  {lang.upper()}: 현재 '결과' 설정={current_result}개, 필요={needed}개")

        if needed > 0:
            synthetic = generate_result_samples(lang, existing_texts, needed)
            new_data[lang] = items + synthetic
        else:
            new_data[lang] = items

    # 3. 저장
    print("\n[3단계] 통합 데이터 저장")
    print("-" * 70)

    total = 0
    for lang, items in new_data.items():
        path = _DATA_DIR / f"{lang}_high_quality.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        result_count = count_result_set(items, lang)
        total += len(items)
        print(f"  ✅ {path} ({len(items)} 항목, '결과' 설정={result_count}개)")

    print(f"\n  총계: {total}개")

    # 4. 검증
    print("\n[4단계] 검증")
    print("-" * 70)
    for lang in ("ko", "en", "zh", "ja", "ru"):
        items = load_high_quality(lang)
        result_count = count_result_set(items, lang)
        print(f"  {lang.upper()}: 총 {len(items)}개, '결과' 설정={result_count}개 ({result_count/len(items)*100:.1f}%)")

    print("\n" + "=" * 70)
    print("✅ '결과' 변수 데이터 보강 완료!")
    print("다음 단계: integrated_ternary_snn_lns.py로 재학습 수행")
    print("=" * 70)


if __name__ == "__main__":
    main()
