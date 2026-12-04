"""
러시아어 "결과" 변수 직접 추가 스크립트 (수정판)

기존 ru_high_quality.jsonl에 "결과" 변수가 포함된 러시아어 샘플을
직접 추가합니다.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "annotated"
RU_FILE = _DATA_DIR / "ru_high_quality.jsonl"

rng = random.Random(42)

# 러시아어 "결과" 변수 포함 템플릿
RU_TEMPLATES = [
    "{actor} пошел в {place} at {condition} for {purpose} and {result}.",
    "{actor} использовал {means} в {place} для {purpose} и {result}.",
    "{actor} пошел в {place} на {means} для {purpose} и {result}.",
    "Когда {condition}, {actor} {result} {purpose} в {place} используя {means}.",
    "{actor} отправился в {place} на {means} в {time} для {purpose}.",
    "{actor} {result} {purpose} в {place} с {means}.",
    "{actor} {result} {purpose} в {place} через {means}.",
]

RU_VALUES = {
    "actor": ["пожарный", "врач", "полиция", "мама", "папа", "ребенок", "студент", "медсестра", "повар", "актер",
              "инженер", "дизайнер", "разработчик", "учитель", "водитель", "курьер", "охранник"],
    "place": ["больницу", "школу", "дом", "парк", "улицу", "ресторан", "театр", "стадион",
              "офис", "лабораторию", "студию", "склад", "завод"],
    "purpose": ["лечение", "образование", "спасение", "помощь", "защиту", "готовку", "выступление", "игру",
                "разработку", "проектирование", "анализ", "производство", "тестирование"],
    "means": ["компьютер", "инструмент", "оборудование", "пешком", "машину", "поезд", "такси",
              "мотоцикл", "велосипед", "ручную тележку", "тележку"],
    "condition": ["дождливый день", "жаркий день", "холодный день", "загруженный день",
                  "выходной", "праздник", "день рождения", "годовщина", "солнечный день", "облачный день"],
    "time": ["Вчера", "Сегодня", "Завтра", "На прошлой неделе", "В эти выходные",
             "Утром", "Днем", "Вечером", "Ночью", "В полночь"],
    "result": ["успех", "неудача", "завершение", "отказ", "конец", "представление",
               "запуск", "выставку", "опубликовал", "завершил", "доставил"],
}


def load_existing() -> list[dict]:
    items = []
    if RU_FILE.exists():
        with open(RU_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def main():
    items = load_existing()
    existing_texts = {item.get("text", "") for item in items}
    print(f"기존 러시아어 샘플: {len(items)}개")

    # 현재 "결과" 설정된 샘플 수 (한국어 키 또는 러시아어 키)
    result_set = 0
    for it in items:
        v = it.get("variables", {})
        if v.get("결과", {}).get("value") or v.get("результат", {}).get("value"):
            result_set += 1
    print(f"'결과' 설정된 샘플: {result_set}개")

    target = 80
    needed = target - result_set
    print(f"추가 필요: {needed}개")

    added = 0
    item_counter = len(items) + 1
    max_iterations = needed * 100
    iteration = 0

    while added < needed and iteration < max_iterations:
        iteration += 1
        template = rng.choice(RU_TEMPLATES)

        selected = {}
        for vt in RU_VALUES:
            selected[vt] = rng.choice(RU_VALUES[vt])

        text = template
        for vt, val in selected.items():
            text = text.replace("{" + vt + "}", str(val))

        if text in existing_texts:
            continue

        # 한국어 키 (모델과 일치) + 러시아어 키 (하위 호환)
        variables = {
            "행위자": {"value": selected["actor"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강"},
            "актер": {"value": selected["actor"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "장소": {"value": selected["place"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강"},
            "место": {"value": selected["place"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "목적": {"value": selected["purpose"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강"},
            "цель": {"value": selected["purpose"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "수단": {"value": selected["means"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강"},
            "средство": {"value": selected["means"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "조건": {"value": selected["condition"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강"},
            "условие": {"value": selected["condition"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "결과": {"value": selected["result"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강"},
            "результат": {"value": selected["result"], "type": "abstractive", "confidence": "MEDIUM", "reason": "러시아어 결과 변수 보강 (원본 키)"},
            "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "언급되지 않음"},
            "время": {"value": selected["time"], "type": "extractive", "confidence": "HIGH", "reason": "러시아어 결과 변수 보강 (원본 키)"},
        }

        item_id = f"ru_result_direct_{item_counter:04d}"
        items.append({
            "item_id": item_id,
            "text": text,
            "language": "ru",
            "variables": variables,
            "source": "result_direct_augmentation",
            "annotated_by": "result_direct_augment",
            "annotated_at": datetime.now().isoformat(),
        })

        existing_texts.add(text)
        item_counter += 1
        added += 1

    # 저장
    with open(RU_FILE, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 검증
    result_set = 0
    for it in items:
        v = it.get("variables", {})
        if v.get("결과", {}).get("value"):
            result_set += 1
    print(f"\n완료: 총 {len(items)}개 샘플, '결과' 설정={result_set}개 ({result_set/len(items)*100:.1f}%)")


if __name__ == "__main__":
    main()
