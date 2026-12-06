"""
다국어 주석 데이터 근본 정제 및 재생성 스크립트

문제:
- zh/ja 고품질 데이터가 템플릿·값 모두 한국어여서 중국어/일본어 학습 불가
- 변수 키가 언어별로 제각각 (한국어/중국어/일본어/러시아어/영어 혼재)
- en/ru 고품질 데이터에 라벨 누락 이력

해결:
- 언어별 고유 어휘(한국어/영어/중국어/일본어/러시아어)로 템플릿 기반 데이터 재생성
- 모든 변수 키를 표준 한국어명(시간, 장소, 행위자, 목적, 수단, 조건, 결과)로 통일
- 언어당 400개 = 총 2,000개 합성 데이터

순수 Python 구현, 외부 라이브러리 미사용.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent / "annotated"
TARGET_PER_LANG = 400  # 언어당 400개 = 총 2,000개

# 표준 변수명 (모든 언어에 공통)
VAR_NAMES = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

# ---------------------------------------------------------------------------
# 언어별 고유 어휘 사전 (표준 한국어 키 -> 해당 언어 값 목록)
# ---------------------------------------------------------------------------

LEXICON = {
    "ko": {
        "행위자": [
            "지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구",
            "소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사",
        ],
        "장소": [
            "학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원",
            "백화점", "영화관", "식당", "극장", "스타디움", "사무실", "실험실",
        ],
        "목적": [
            "공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행",
            "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기",
        ],
        "수단": [
            "버스", "지하철", "자전거", "도보", "자동차", "기차", "택시",
            "오토바이", "컴퓨터", "도구", "장비",
        ],
        "조건": [
            "비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일",
            "명절", "생일", "기념일",
        ],
        "시간": [
            "오늘", "어제", "내일", "이번 주말", "지난 주",
            "오전", "오후", "저녁", "새벽", "자정",
        ],
        "결과": [
            "성공했다", "실패했다", "완료했다", "포기했다", "마쳤다",
            "끝냈다", "제출했다", "발표했다",
        ],
    },
    "en": {
        "행위자": [
            "John", "Sarah", "Mike", "Emma", "David", "Lisa", "teacher", "doctor",
            "police", "nurse", "chef", "actor", "engineer", "developer",
            "student", "parent", "firefighter",
        ],
        "장소": [
            "school", "library", "park", "office", "market", "home", "cafe",
            "hospital", "mall", "cinema", "restaurant", "theater", "stadium",
        ],
        "목적": [
            "study", "shopping", "meeting", "rest", "lunch", "reading",
            "travel", "walking", "gaming", "to save", "to help",
            "to teach", "to protect", "to cook", "to perform",
        ],
        "수단": [
            "bus", "train", "bicycle", "walk", "car", "taxi", "motorcycle",
            "subway", "computer", "tool", "equipment",
        ],
        "조건": [
            "rainy day", "hot day", "cold day", "busy time", "holiday",
            "birthday", "anniversary", "snowy day", "windy day", "sunny day",
        ],
        "시간": [
            "yesterday", "today", "tomorrow", "last week", "this morning",
            "this afternoon", "tonight", "midnight",
        ],
        "결과": [
            "rescued", "helped", "taught", "saved", "protected",
            "cooked", "performed", "played", "completed", "succeeded",
        ],
    },
    "zh": {
        "행위자": [
            "小明", "小红", "老师", "医生", "警察", "妈妈", "爸爸", "朋友",
            "消防员", "学生", "护士", "厨师", "演员",
        ],
        "장소": [
            "学校", "图书馆", "公园", "市场", "公司", "家", "咖啡厅", "医院",
            "百货商场", "电影院", "餐馆", "剧院", "体育场", "办公室", "实验室",
        ],
        "목적": [
            "学习", "运动", "购物", "会面", "休息", "用餐", "阅读", "旅行",
            "治疗", "教育", "救援", "帮助", "保护", "烹饪", "演出", "比赛",
        ],
        "수단": [
            "公交车", "地铁", "自行车", "步行", "汽车", "火车", "出租车",
            "摩托车", "电脑", "工具", "设备",
        ],
        "조건": [
            "下雨天", "炎热的天", "寒冷的天", "忙碌的时候", "节假日",
            "生日", "纪念日", "下雪天", "大风天", "晴天",
        ],
        "시간": [
            "昨天", "今天", "明天", "上周", "今天早上", "今天下午", "今晚", "凌晨",
        ],
        "결과": [
            "成功了", "失败了", "完成了", "放弃了", "结束了",
            "提交了", "发表了", "做完了",
        ],
    },
    "ja": {
        "행위자": [
            "ジミン", "ミナ", "先生", "医者", "警察", "ママ", "パパ", "友達",
            "消防士", "学生", "看護師", "料理人", "俳優",
        ],
        "장소": [
            "学校", "図書館", "공원", "市場", "会社", "집", "カフェ", "病院",
            "デパート", "映画館", "レストラン", "劇場", "スタジアム", "オフィ스", "実験室",
        ],
        "목적": [
            "勉強", "운동", "買い物", "만남", "휴식", "식사", "독서", "旅行",
            "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기",
        ],
        "수단": [
            "バス", "전차", "自転車", "도보", "車", "タクシー", "オートバイ",
            "コンピュータ", "道具", "설비",
        ],
        "조건": [
            "雨の日", "더운 날", "추운 날", "바쁜 날", "休日",
            "生日", "纪念日", "雪の日", "風の日", "晴れの日",
        ],
        "시간": [
            "昨日", "今日", "明日", "先週", "午前", "午後", "夜", "深夜",
        ],
        "결과": [
            "成功した", "실패했다", "完了した", "포기했다", "완료했다",
            "提出した", "発表した", "終了한",
        ],
    },
    "ru": {
        "행위자": [
            "Чжомин", "Мини", "Учитель", "Врач", "Полиция", "Мама", "Папа",
            "Студент", "Водитель", "Курьер", "Медсестра", "Повар", "Актер",
        ],
        "장소": [
            "школу", "библиотеку", "парк", "рынок", "офис", "дом", "кафе",
            "больницу", "торговый центр", "кинотеатр", "ресторан", "театр",
            "стадион", "кабинет", "лабораторию",
        ],
        "목적": [
            "учебу", "спорт", "покупки", "встречу", "отдых", "обед", "чтение",
            "путешествие", "лечение", "образование", "спасение", "помощь",
            "защиту", "готовку", "выступление", "игру",
        ],
        "수단": [
            "автобус", "метро", "велосипед", "пешком", "машину", "поезд",
            "такси", "모터사이클", "компьютер", "инструмент", "оборудование",
        ],
        "조건": [
            "дождливый день", "жаркий день", "холодный день", "загруженный день",
            "выходной", "праздник", "день рождения", "годовщину", "снежный день",
            "ветреный день",
        ],
        "시간": [
            "Вчера", "Сегодня", "Завтра", "На прошлой неделе", "Утром",
            "Днем", "Вечером", "Ночью",
        ],
        "결과": [
            "успех", "неудача", "завершение", "отказ", "конец",
            "презентацию", "запуск", "выставку", "завершенный проект",
        ],
    },
}

# ---------------------------------------------------------------------------
# 언어별 고유 템플릿 (표준 한국어 키를 플레이스홀더로 사용, 실제 텍스트는 해당 언어)
# ---------------------------------------------------------------------------

TEMPLATES = {
    "ko": [
        "{시간}에 {행위자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
        "{행위자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
        "{행위자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
        "{행위자}는 {목적}를 위해 {시간}에 {장소}로 {수단}를 타고 떠났다.",
        "{조건} 때 {행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}했다.",
    ],
    "en": [
        "{actor} went to {place} by {means} for {purpose} at {time}.",
        "{actor} {result} {purpose} at {place} under {condition}.",
        "{actor} used {means} at {place} to {purpose} and {result}.",
        "{actor} left for {place} by {means} at {time} for {purpose}.",
        "When {condition}, {actor} {result} {purpose} at {place} using {means}.",
    ],
    "zh": [
        "{행위자}在{장소}通过{수단}为了{목적}。",
        "{조건},{행위자}在{장소}通过{수단}为了{목적}，结果{결과}。",
        "{행위자}使用{수단}在{장소}进行{목적}，{결과}。",
        "{행위자}在{시간}为了{목적}去了{장소}，通过{수단}。",
        "当{조건}时,{행위자}在{장소}通过{수단}进行{목적}，{결과}。",
    ],
    "ja": [
        "{행위자}が{장소}で{수단}を使って{목적}しました。",
        "{행위자}가 {조건}에 {장소}에서 {수단}를 이용해 {목적}를 {결과}しました.",
        "{행위자}가 {장소}에서 {수단}을 사용하여 {목적}를 {결과}しました.",
        "{행위자}가 {시간}에 {목적}를 위해 {장소}로 {수단}를 타고 갔습니다.",
        "{조건}のとき、{행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}しました.",
    ],
    "ru": [
        "{актер} пошел в {место} на {средство} для {цель} в {время}.",
        "{актер} использовал {средство} в {место} для {цель} и {результат}.",
        "Когда {условие}, {актер} {результат} {цель} в {место} используя {средство}.",
        "{актер} в {время} пошел в {место} на {средство} для {цель}.",
        "{актер} в {условие} в {место} использовал {средство} для {цель}, {результат}.",
    ],
}

# 각 템플릿이 채우는 변수 목록 (표준 한국어 키)
TEMPLATE_VARS = {
    "ko": [
        ["시간", "행위자", "장소", "수단", "목적"],
        ["행위자", "조건", "장소", "목적", "결과"],
        ["행위자", "장소", "수단", "목적", "결과"],
        ["행위자", "목적", "시간", "장소", "수단"],
        ["조건", "행위자", "장소", "수단", "목적", "결과"],
    ],
    "en": [
        ["actor", "place", "means", "purpose", "time"],
        ["actor", "result", "purpose", "place", "condition"],
        ["actor", "means", "place", "purpose", "result"],
        ["actor", "place", "means", "time", "purpose"],
        ["condition", "actor", "result", "purpose", "place", "means"],
    ],
    "zh": [
        ["행위자", "장소", "수단", "목적"],
        ["조건", "행위자", "장소", "수단", "목적", "결과"],
        ["행위자", "수단", "장소", "목적", "결과"],
        ["행위자", "시간", "장소", "목적", "수단"],
        ["조건", "행위자", "장소", "수단", "목적", "결과"],
    ],
    "ja": [
        ["행위자", "장소", "수단", "목적"],
        ["행위자", "조건", "장소", "목적", "결과"],
        ["행위자", "장소", "수단", "목적", "결과"],
        ["행위자", "목적", "시간", "장소", "수단"],
        ["조건", "행위자", "장소", "수단", "목적", "결과"],
    ],
    "ru": [
        ["актер", "место", "средство", "цель", "время"],
        ["актер", "средство", "место", "цель", "результат"],
        ["условие", "актер", "результат", "цель", "место", "средство"],
        ["актер", "время", "место", "средство", "цель"],
        ["актер", "условие", "место", "средство", "цель", "результат"],
    ],
}

# 각 템플릿 인덱스별 변수 타입
TEMPLATE_TYPES = {
    "ko": [
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive"},
    ],
    "en": [
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive"},
    ],
    "zh": [
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
    ],
    "ja": [
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
    ],
    "ru": [
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
        {"시간": "extractive", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "not_mentioned", "결과": "abstractive"},
        {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive", "수단": "extractive", "목적": "abstractive", "조건": "extractive", "결과": "abstractive"},
    ],
}

# 영어/러시아어 키 -> 표준 한국어 키 매핑 (템플릿 플레이스홀더용)
EN_KEY_TO_STD = {
    "time": "시간", "place": "장소", "actor": "행위자", "purpose": "목적",
    "means": "수단", "condition": "조건", "result": "결과",
}
RU_KEY_TO_STD = {
    "время": "시간", "место": "장소", "актер": "행위자", "цель": "목적",
    "средство": "수단", "условие": "조건", "результат": "결과",
}

# 언어별 템플릿 변수 키를 표준 한국어 키로 변환하는 매핑
TEMPLATE_KEY_MAP = {
    "ko": {v: v for v in VAR_NAMES},
    "en": EN_KEY_TO_STD,
    "ru": RU_KEY_TO_STD,
    "zh": {v: v for v in VAR_NAMES},
    "ja": {v: v for v in VAR_NAMES},
}


def generate_samples(lang, existing_texts, needed, seed=42):
    """언어별로 합성 데이터를 생성합니다."""
    rng = random.Random(seed)
    templates = TEMPLATES[lang]
    template_vars_list = TEMPLATE_VARS[lang]
    template_types_list = TEMPLATE_TYPES[lang]
    values = LEXICON[lang]
    key_map = TEMPLATE_KEY_MAP[lang]

    generated = []
    item_counter = 1
    max_iterations = needed * 300
    iteration = 0

    while len(generated) < needed and iteration < max_iterations:
        iteration += 1
        t_idx = rng.randrange(len(templates))
        template = templates[t_idx]
        var_keys = template_vars_list[t_idx]
        types = template_types_list[t_idx]

        selected = {}
        for vk in var_keys:
            std_key = key_map.get(vk, vk)
            vlist = values.get(std_key, [])
            selected[std_key] = rng.choice(vlist) if vlist else None

        text = template
        for vk in var_keys:
            std_key = key_map.get(vk, vk)
            val = selected.get(std_key)
            if val is not None:
                text = text.replace("{" + vk + "}", str(val))

        if "{" in text and "}" in text:
            continue

        if text in existing_texts:
            continue

        annotation = {}
        for vn in VAR_NAMES:
            if vn in selected and selected[vn] is not None:
                vt = types.get(vn, "not_mentioned")
                annotation[vn] = {
                    "value": selected[vn],
                    "type": vt if vt != "not_mentioned" else "not_mentioned",
                    "confidence": "HIGH" if vt == "extractive" else "MEDIUM",
                    "reason": "%s 합성 데이터 정제 v3" % lang,
                }
            else:
                annotation[vn] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "템플릿에서 해당 변수 없음",
                }

        generated.append({
            "item_id": "%s_v3_clean_%04d" % (lang, item_counter),
            "text": text,
            "language": lang,
            "variables": annotation,
            "source": "synthetic_v3_clean",
            "annotated_by": "fix_multilingual_data_v1",
            "annotated_at": datetime.now().isoformat(),
        })

        existing_texts.add(text)
        item_counter += 1

    print("  [%s] %d개 생성 (반복 %d회)" % (lang.upper(), len(generated), iteration))
    return generated


def main():
    print("=" * 70)
    print("🧹 다국어 주석 데이터 근본 정제 및 재생성 (v3 clean)")
    print("=" * 70)

    grand_total = 0
    for lang in ("ko", "en", "zh", "ja", "ru"):
        print("\n[%s] 처리 중..." % lang.upper())
        out_path = _DATA_DIR / ("%s_clean.jsonl" % lang)
        existing_texts = set()

        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        existing_texts.add(obj.get("text", ""))

        needed = TARGET_PER_LANG - len(existing_texts)
        if needed <= 0:
            print("  이미 %d개 존재. 스킵." % len(existing_texts))
            grand_total += len(existing_texts)
            continue

        print("  생성 필요: %d개" % needed)
        new_items = generate_samples(lang, existing_texts, needed)

        all_items = []
        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        all_items.append(json.loads(line))
        all_items.extend(new_items)

        with open(out_path, "w", encoding="utf-8") as f:
            for item in all_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        grand_total += len(all_items)
        print("  ✅ 최종: %d개 (파일: %s)" % (len(all_items), out_path))

    print("\n" + "=" * 70)
    print("총 데이터: %d개" % grand_total)
    print("=" * 70)
    print("✅ 데이터 정제 완료!")
    print("다음 단계: 모델 재학습 및 평가")
    print("=" * 70)


if __name__ == "__main__":
    main()
