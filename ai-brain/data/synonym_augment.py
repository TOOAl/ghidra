"""
동의어 기반 데이터 증강 스크립트 (Synonym Augmentation)

순수 Python 구현, 외부 라이브러리 미사용.
각 언어별 동의어 사전을 활용해 문장을 변형하고,
학습 데이터를 5~10배로 확장합니다.

실행 방법:
    python synonym_augment.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

_DATA_DIR = Path(__file__).resolve().parent / "annotated"
OUTPUT_DIR = _DATA_DIR

rng = random.Random(42)

# ---------------------------------------------------------------------------
# 언어별 동의어 사전 (동의어 그룹)
# ---------------------------------------------------------------------------

SYNONYMS = {
    "ko": {
        # 행위자
        "지민이": ["민수", "소연", "현우", "영희", "아이", "학생", "친구"],
        "민수": ["지민이", "소연", "현우", "영희", "아이", "학생", "친구"],
        "소방관": ["의사", "경찰", "간호사", "구조대원", "구급대원"],
        "의사": ["소방관", "경찰", "간호사", "치료사", "약사"],
        "엄마": ["어머니", "엄마님", "맘", "주부"],
        "아빠": ["아버지", "아빠님", "아빠", "most"],
        "선생님": ["교사", "강사", "교수", "강사님"],
        "학생": ["수험생", "초등학생", "중학생", "고등학생", "대학생"],
        "개발자": ["엔지니어", "프로그래머", "코더", "개발자님"],
        "엔지니어": ["개발자", "기술자", "전문가"],
        # 장소
        "학교": ["교실", "캠퍼스", "학원", "교육 기관"],
        "도서관": ["책방", "열람실", "독서실", "도서실"],
        "공원": ["놀이터", "공원지", "산책로", "휴식 공간"],
        "시장": ["상점", "시장터", "상가", "매장"],
        "회사": ["사무실", "직장", "기업", "회사"],
        "집": ["가정", "주택", "거처", "집"],
        "카페": ["커피숍", "카페테리아", "다방"],
        "병원": ["의원", "클리닉", "치료실", "병원"],
        # 목적
        "공부": ["학습", "교육", "수업", "공부"],
        "운동": ["체육", "헬스", "스포츠", "운동"],
        "쇼핑": ["구매", "장보기", "소비", "쇼핑"],
        "만남": ["면회", "대화", "미팅", "만남"],
        "휴식": ["휴양", "휴식", "쉬기", "휴식"],
        "식사": ["끼니", "밥", "음식", "식사"],
        # 수단
        "버스": ["시내버스", "교통수단", "대중교통"],
        "지하철": ["전철", "지하철", "지하철"],
        "자동차": ["차", "승용차", "자동차"],
        "도보": ["걸음", "걷기", "도보"],
        # 조건
        "비 오는 날": ["우천", "비내리는 날", "장마"],
        "더운 날": ["폭염", "여름날", "더위"],
        "추운 날": ["한파", "겨울날", "추위"],
        "휴일": ["공휴일", "명절", "휴일"],
        # 결과
        "성공했다": ["완료했다", "이루었다", "성공", "성공했다"],
        "실패했다": ["포기했다", "실패", "못했다"],
        "완료했다": ["끝냈다", "마쳤다", "완료"],
        "마쳤다": ["끝냈다", "완료했다", "마침"],
    },
    "en": {
        "John": ["Mike", "David", "Tom", "Chris", "Alex"],
        "Sarah": ["Emma", "Lisa", "Jane", "Anna", "Lucy"],
        "teacher": ["instructor", "professor", "educator", "coach"],
        "doctor": ["physician", "surgeon", "medic"],
        "school": ["college", "academy", "institution"],
        "hospital": ["clinic", "medical center"],
        "study": ["learn", "education", "reading"],
        "shopping": ["buying", "purchase"],
        "bus": ["coach", "public transport"],
        "car": ["vehicle", "automobile"],
        "rainy day": ["wet day", "showery day"],
        "success": ["achievement", "completion"],
        "completed": ["finished", "done", "ended"],
    },
    "zh": {
        "小明": ["小红", "小王", "小李", "张三"],
        "学校": ["大学", "学院", "教育机构"],
        "医院": ["诊所", "医疗中心"],
        "学习": ["教育", "读书"],
        "购物": ["买东西", "消费"],
    },
    "ja": {
        "ジミン": ["ミンス", "ソヨン", "현우", "タカシ"],
        "学校": ["大学", "学園", "教育機関"],
        "病院": ["クリニック", "医療センター"],
        "勉強": ["学習", "教育"],
        "買い物": ["買物", "消費"],
    },
    "ru": {
        "Чжомин": ["Мини", "Учитель", "Врач"],
        "школу": ["университет", "академию"],
        "больницу": ["клинику", "медицинский центр"],
        "учиться": ["обучение", "образование"],
        "покупки": ["покупать", "потребление"],
    },
}


def get_synonyms(lang: str, word: str) -> list[str]:
    """단어의 동의어 리스트를 반환합니다."""
    return SYNONYMS.get(lang, {}).get(word, [])


def _is_cjk_char(ch: str) -> bool:
    """중국어/일본어/한글 문자인지 확인합니다."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x3040 <= code <= 0x30FF  # Japanese Hiragana/Katakana
        or 0xAC00 <= code <= 0xD7A3  # Korean Hangul
    )


def replace_with_synonym(
    text: str,
    lang: str,
    replace_prob: float = 0.3,
    max_replacements: int = 3,
) -> str:
    """
    텍스트 내 단어를 동의어로 확률적으로 교체합니다.

    영어는 공백 단위, CJK/러시아어는 문자/구 단위로 교체합니다.

    Args:
        text: 원본 텍스트
        lang: 언어 코드
        replace_prob: 교체 확률
        max_replacements: 최대 교체 횟수

    Returns:
        변형된 텍스트
    """
    syns_dict = SYNONYMS.get(lang, {})
    if not syns_dict:
        return text

    # 영어: 공백 단위, 그 외: 전체 텍스트에서 직접 매칭
    if lang == "en":
        words = text.split()
        replaced = words[:]
        count = 0
        indices = list(range(len(words)))
        rng.shuffle(indices)

        for i in indices:
            if count >= max_replacements:
                break
            if rng.random() > replace_prob:
                continue
            word = words[i]
            syns = syns_dict.get(word, [])
            if syns:
                replaced[i] = rng.choice(syns)
                count += 1

        return " ".join(replaced)
    else:
        # CJK/러시아어: 사전에 있는 단어를 텍스트에서 직접 찾아 교체
        result = text
        count = 0
        # 긴 단어부터 매칭 (부분 매칭 방지)
        sorted_words = sorted(syns_dict.keys(), key=len, reverse=True)
        for word in sorted_words:
            if count >= max_replacements:
                break
            if word not in result:
                continue
            if rng.random() > replace_prob:
                continue
            syns = syns_dict[word]
            if not syns:
                continue
            replacement = rng.choice(syns)
            result = result.replace(word, replacement, 1)
            count += 1

        return result


def load_items(lang: str) -> list[dict]:
    """언어별 주석 데이터를 로드합니다."""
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
    """아이템 리스트를 JSONL로 저장합니다."""
    path = _DATA_DIR / f"{lang}_high_quality.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def augment_items(
    items: list[dict],
    lang: str,
    multiplier: int = 3,
    seed: int = 42,
) -> list[dict]:
    """
    동의어 교체로 아이템을 증강합니다.

    Args:
        items: 원본 아이템 리스트
        lang: 언어 코드
        multiplier: 증강 배수 (예: 3 = 원본 + 3배 변형)
        seed: 랜덤 시드

    Returns:
        증강된 아이템 리스트 (원본 포함)
    """
    local_rng = random.Random(seed)
    augmented = list(items)  # 원본 포함

    seen_texts = {item.get("text", "") for item in items}

    target_new = len(items) * multiplier
    generated = 0
    max_attempts = target_new * 10

    while generated < target_new and max_attempts > 0:
        max_attempts -= 1
        base = local_rng.choice(items)
        text = base.get("text", "")

        # 동의어 교체
        new_text = replace_with_synonym(text, lang, replace_prob=0.35, max_replacements=4)

        if new_text == text or new_text in seen_texts:
            continue

        # 새 아이템 생성 (변수 정보는 원본과 동일, source만 변경)
        new_item = dict(base)
        new_item["item_id"] = f"{lang}_syn_{generated + 1:04d}"
        new_item["text"] = new_text
        new_item["source"] = "synonym_augmentation"
        new_item["annotated_by"] = "synonym_augment_v1"

        augmented.append(new_item)
        seen_texts.add(new_text)
        generated += 1

    print(f"  {lang.upper()}: 원본 {len(items)}개 → 증강 후 {len(augmented)}개 (+{generated}개)")
    return augmented


def main():
    print("=" * 70)
    print("🔄 동의어 기반 데이터 증강 (Synonym Augmentation)")
    print("=" * 70)

    total_original = 0
    total_augmented = 0

    for lang in ("ko", "en", "zh", "ja", "ru"):
        print(f"\n[{lang.upper()}] 처리 중...")
        items = load_items(lang)
        print(f"  원본 데이터: {len(items)}개")
        total_original += len(items)

        augmented = augment_items(items, lang, multiplier=3)
        save_items(lang, augmented)
        total_augmented += len(augmented)

    print(f"\n{'=' * 70}")
    print(f"원본 총계: {total_original}개")
    print(f"증강 후 총계: {total_augmented}개")
    print(f"증가 비율: {total_augmented / max(total_original, 1):.1f}배")
    print("=" * 70)
    print("✅ 동의어 증강 완료!")
    print("다음 단계: hybrid_rule_neural.py로 하이브리드 모델 구현")
    print("=" * 70)


if __name__ == "__main__":
    main()
