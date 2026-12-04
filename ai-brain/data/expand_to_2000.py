"""
주석 데이터 2,000개 이상으로 대폭 확장 스크립트 (Expand to 2,000+)

최고 성능을 위한 대용량 학습 데이터 구축.
언어별 400개씩 (ko, en, zh, ja, ru 각각 400개 = 총 2,000개)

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

# 언어별 변수명 매핑 (한국어 키 기준)
LANG_VAR_NAMES = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
    "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
}

# 러시아어 원본 키 → 한국어 키 매핑 (하위 호환성)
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
    """기존 고품질 주석 데이터를 로드합니다."""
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


def normalize_ru_keys(item: dict) -> dict:
    """러시아어 항목의 원본 키를 한국어 키로 통일합니다."""
    if item.get("language") != "ru":
        return item
    new_vars = {}
    for key, val in item.get("variables", {}).items():
        new_key = RU_KEY_MAP.get(key, key)
        new_vars[new_key] = val
    item["variables"] = new_vars
    return item


def count_result_set(items: list[dict]) -> int:
    """'결과' 변수가 설정된 샘플 수를 반환합니다.
    영어는 'result' 키, 다른 언어는 '결과' 키를 확인합니다."""
    count = 0
    for item in items:
        variables = item.get("variables", {})
        lang = item.get("language", "ko")
        if lang == "en":
            if variables.get("result", {}).get("value") is not None:
                count += 1
        else:
            if variables.get("결과", {}).get("value") is not None:
                count += 1
    return count


def generate_synthetic_samples(
    lang: str,
    existing_texts: set,
    needed: int,
    seed: int = 42,
) -> list[dict]:
    """
    특정 언어에 대한 합성 주석 데이터를 생성합니다.
    """
    rng = random.Random(seed)
    var_names = LANG_VAR_NAMES.get(lang, LANG_VAR_NAMES["ko"])

    # 언어별 확장 패턴 (템플릿 + 값 사전 + 변수 타입)
    patterns = _get_patterns(lang)

    generated = []
    item_counter = 1
    max_iterations = needed * 200
    iteration = 0

    # 각 언어의 var_names → 패턴 values 키 매핑 (pattern은 한국어 키 사용)
    # 영어와 한국어는 이미 키가 일치하므로 매핑 불필요
    key_maps = {
        "ko": {},  # identity
        "en": {},  # identity - 영어 키가 일치
        "zh": {},  # 이미 한국어 키 사용
        "ja": {"時間": "시간", "場所": "장소", "행동자": "행위자", "目的": "목적", "手段": "수단"},
        "ru": {"время": "시간", "место": "장소", "актер": "행위자", "цель": "목적", "средство": "수단", "условие": "조건"},
    }

    while len(generated) < needed and iteration < max_iterations:
        iteration += 1
        pattern = rng.choice(patterns)

        selected_values = {}
        for vt in var_names:
            # 언어별 키 매핑을 통해 pattern values에서 조회
            lookup_key = key_maps.get(lang, {}).get(vt, vt)
            values = pattern["values"].get(lookup_key, [])
            selected_values[vt] = rng.choice(values) if values else None

        # 템플릿에 값 대입
        text = pattern["template"]
        for vt in var_names:
            val = selected_values.get(vt)
            if val is not None:
                text = text.replace("{" + vt + "}", str(val))

        if text in existing_texts:
            continue

        # 어노테이션 구성
        annotation = {}
        for vt in var_names:
            val = selected_values.get(vt)
            var_type = pattern["types"].get(vt, "not_mentioned")

            if val is not None and var_type != "not_mentioned":
                annotation[vt] = {
                    "value": val,
                    "type": var_type,
                    "confidence": "HIGH" if var_type == "extractive" else "MEDIUM",
                    "reason": f"{lang} 합성 데이터 v2",
                }
            else:
                annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "템플릿에서 해당 변수 없음",
                }

        # 러시아어는 원본 키도 포함
        if lang == "ru":
            ru_annotation = {}
            for vt, val in annotation.items():
                ru_annotation[vt] = val
                # 원본 러시아어 키 추가
                for ko_k, ru_k in RU_KEY_MAP.items():
                    if vt == ru_k:
                        ru_annotation[ko_k] = val
            # 한국어 키 보장
            if "결과" not in ru_annotation:
                ru_annotation["결과"] = annotation.get("결과", {"value": None, "type": "not_mentioned", "confidence": None, "reason": ""})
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


def _get_patterns(lang: str) -> list[dict]:
    """언어별 확장 패턴 반환."""

    # 공통 값 사전
    common_values = {
        "ko": {
            "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구", "동생", "형",
                       "소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사", "요리사", "배우",
                       "엔지니어", "디자이너", "개발자", "연구원", "분석가", "예술가", "작가", "음악가",
                       "할아버지", "할머니", "삼촌", "이모", "고모", "사촌", "이웃", "동료",
                       "여행자", "배낭여행자", "관광객", "출장객", "가족", "연인", "친구들",
                       "유튜버", "블로거", "인플루언서", "스트리머", "팟캐스터", "에디터",
                       "운전기사", "배달원", "우체부", "청소부", "경비원"],
            "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원", "백화점", "영화관",
                     "병원", "식당", "극장", "스타디움", "사무실", "실험실", "스튜디오", "현장", "창고",
                     "공장", "작업실", "버스 정류장", "지하철 역", "병원 앞", "학교 정문", "카페 앞",
                     "극장 앞", "시골", "도시", "바닷가", "산", "호수", "온천", "휴양지", "캠핑장",
                     "도로", "골목길", "건물", "상가", "아파트", "주차장", "교차로",
                     "제주도", "부산", "서울", "강릉", "제천", "안동", "경주", "여수",
                     "회의실", "호텔", "오피스", "라운지", "테라스", "옥상",
                     "체육관"],
            "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행", "산책", "게임",
                     "치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기",
                     "개발", "설계", "분석", "제조", "테스트", "창작", "녹음", "그림",
                     "만남", "면회", "예약", "상담", "치료", "수업", "공연 관람",
                     "휴가", "여행", "산책", "낚시", "캠핑", "등산", "수영", "피크닉",
                     "배달", "우편", "청소", "경비", "이사", "운반", "수리",
                     "관광", "탐험", "학습", "비즈니스", "휴양", "체험", "모험", "순례",
                     "작업", "창작", "연습", "운동", "공부", "명상", "기록", "촬영",
                     "회의", "상담", "계약", "협상", "면담", "인터뷰", "발표", "브레인스토밍",
                     "촬영", "녹음", "편집", "업로드", "생중계", "스트리밍"],
            "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시", "오토바이",
                     "컴퓨터", "도구", "장비", "소프트웨어", "기계", "카메라", "악기", "붓",
                     "자동차", "택시", "기차", "버스", "지하철", "자전거", "도보", "오토바이",
                     "오토바이", "자전거", "자동차", "도보", "손수레", "카트",
                     "KTX", "비행기", "버스", "자동차", "배", "자전거", "도보",
                     "노트북", "캔버스", "카메라", "악기", "요가 매트", "덤벨", "노트", "펜",
                     "스마트폰", "카메라", "마이크", "녹음기", "편집 프로그램", "노트북"],
            "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일", "명절", "생일", "기념일",
                     "비 오는 날", "눈 오는 날", "바람 부는 날", "화창한 날", "흐린 날", "안개 낀 날",
                     "계약서", "제안서", "포트폴리오", "시제품", "샘플", "자료", "노트북"],
            "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후", "저녁", "새벽", "자정"],
            "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다", "끝냈다", "제출했다", "발표했다",
                     "즐겼다", "휴식했다", "사진 찍었다", "기억했다", "기록했다", "추억했다",
                     "올렸다", "공개했다", "방송했다", "공유했다", "게시했다", "스트리밍했다",
                     "완료했다", "배달했다", "전달했다", "청소했다", "수리했다", "옮겼다",
                     "완성했다", "완료했다", "기록했다", "촬영했다", "공개했다", "발표했다"],
        },
        "en": {
            "행위자": ["John", "Sarah", "Mike", "Emma", "David", "Lisa", "teacher", "parent", "friend", "brother",
                       "firefighter", "doctor", "police", "teacher", "parent", "nurse", "chef", "actor",
                       "engineer", "designer", "developer", "researcher", "analyst", "artist", "writer", "musician",
                       "grandfather", "grandmother", "uncle", "aunt", "cousin", "neighbor", "colleague",
                       "traveler", "backpacker", "tourist", "business traveler", "student", "family", "couple", "friends",
                       "YouTuber", "blogger", "influencer", "streamer", "podcaster", "editor",
                       "driver", "delivery person", "mail carrier", "cleaner", "guard"],
            "장소": ["school", "library", "park", "office", "market", "home", "cafe", "hospital", "mall", "cinema",
                     "hospital", "school", "street", "home", "restaurant", "theater", "stadium",
                     "office", "laboratory", "studio", "site", "warehouse", "factory", "workshop",
                     "bus stop", "subway station", "hospital entrance", "school gate", "cafe entrance", "theater entrance",
                     "countryside", "city", "beach", "mountain", "lake", "spa", "resort", "campsite",
                     "Jeju", "Busan", "Seoul", "Gangneung", "Jecheon", "Andong", "Gyeongju", "Yeosu",
                     "conference room", "hotel", "office", "lounge", "terrace", "rooftop",
                     "gym"],
            "목적": ["study", "shopping", "meeting", "rest", "lunch", "reading", "travel", "walking", "gaming",
                     "to save", "to help", "to teach", "to protect", "to cook", "to perform", "to play",
                     "develop", "design", "analyze", "manufacture", "test", "create", "record", "draw",
                     "meeting", "visiting", "reservation", "consultation", "treatment", "class", "watching performance",
                     "vacation", "travel", "walking", "fishing", "camping", "hiking", "swimming", "picnic",
                     "delivery", "mail", "cleaning", "security", "moving", "transportation", "repair",
                     "sightseeing", "exploration", "learning", "business", "retreat", "experience", "adventure", "pilgrimage",
                     "work", "creation", "practice", "exercise", "study", "meditation", "recording", "shooting",
                     "meeting", "consultation", "contract", "negotiation", "interview", "presentation", "brainstorming",
                     "shooting", "recording", "editing", "uploading", "live streaming", "broadcasting"],
            "수단": ["bus", "train", "bicycle", "car", "walk", "taxi", "motorcycle", "subway",
                     "computer", "tool", "equipment", "software", "machine", "camera", "instrument", "brush",
                     "car", "taxi", "train", "bus", "subway", "bicycle", "walk", "motorcycle",
                     "motorcycle", "bicycle", "car", "walk", "handcart", "cart",
                     "KTX", "airplane", "bus", "car", "ship", "bicycle", "walk",
                     "laptop", "canvas", "camera", "instrument", "yoga mat", "dumbbell", "notebook", "pen",
                     "smartphone", "camera", "microphone", "recorder", "editing software", "laptop"],
            "조건": ["rainy day", "emergency", "busy time", "holiday", "birthday", "anniversary",
                     "rainy day", "snowy day", "windy day", "sunny day", "cloudy day", "foggy day",
                     "contract", "proposal", "portfolio", "prototype", "sample", "material", "laptop"],
            "시간": ["yesterday", "today", "tomorrow", "last week", "this morning", "this afternoon", "tonight", "midnight"],
            "결과": ["rescued", "helped", "taught", "saved", "protected", "cooked", "performed", "played",
                     "completed", "succeeded", "submitted", "presented", "launched", "exhibited",
                     "enjoyed", "rested", "took photos", "remembered", "recorded", "cherished",
                     "uploaded", "released", "broadcasted", "shared", "posted", "streamed",
                     "completed", "delivered", "transferred", "cleaned", "repaired", "moved",
                     "finished", "completed", "recorded", "shot", "published", "presented"],
        },
    }

    # 언어별 패턴 템플릿
    patterns_by_lang = {
        "ko": [
            {"template": "{시간}에 {행위자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
             "values": {"시간": common_values["ko"]["시간"], "행위자": common_values["ko"]["행위자"],
                        "장소": common_values["ko"]["장소"], "수단": common_values["ko"]["수단"],
                        "목적": common_values["ko"]["목적"]},
             "types": {"시간": "extractive", "장소": "extractive", "행위자": "extractive",
                       "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
            {"template": "{행위자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
             "values": {"행위자": common_values["ko"]["행위자"], "조건": common_values["ko"]["조건"],
                        "장소": common_values["ko"]["장소"], "목적": common_values["ko"]["목적"],
                        "결과": common_values["ko"]["결과"]},
             "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                       "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive"}},
            {"template": "{행위자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
             "values": {"행위자": common_values["ko"]["행위자"], "장소": common_values["ko"]["장소"],
                        "수단": common_values["ko"]["수단"], "목적": common_values["ko"]["목적"],
                        "결과": common_values["ko"]["결과"]},
             "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                       "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
            {"template": "{행위자}는 {목적}를 위해 {시간}에 {장소}로 {수단}를 타고 떠났다.",
             "values": {"행위자": common_values["ko"]["행위자"], "목적": common_values["ko"]["목적"],
                        "시간": common_values["ko"]["시간"], "장소": common_values["ko"]["장소"],
                        "수단": common_values["ko"]["수단"]},
             "types": {"시간": "extractive", "장소": "extractive", "행위자": "extractive",
                       "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive"}},
            {"template": "{조건} 때 {행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}했다.",
             "values": {"조건": common_values["ko"]["조건"], "행위자": common_values["ko"]["행위자"],
                        "장소": common_values["ko"]["장소"], "수단": common_values["ko"]["수단"],
                        "목적": common_values["ko"]["목적"], "결과": common_values["ko"]["결과"]},
             "types": {"시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
                       "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive"}},
        ],
        "en": [
            {"template": "{actor} went to {place} by {means} for {purpose} at {time}.",
             "values": {"actor": common_values["en"]["행위자"], "place": common_values["en"]["장소"],
                        "means": common_values["en"]["수단"], "purpose": common_values["en"]["목적"],
                        "time": common_values["en"]["시간"]},
             "types": {"time": "extractive", "place": "extractive", "actor": "extractive",
                       "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
            {"template": "{actor} {result} {purpose} at {place} under {condition}.",
             "values": {"actor": common_values["en"]["행위자"], "result": common_values["en"]["결과"],
                        "purpose": common_values["en"]["목적"], "place": common_values["en"]["장소"],
                        "condition": common_values["en"]["조건"]},
             "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                       "purpose": "abstractive", "means": "not_mentioned", "condition": "extractive", "result": "abstractive"}},
            {"template": "{actor} used {means} at {place} to {purpose} and {result}.",
             "values": {"actor": common_values["en"]["행위자"], "means": common_values["en"]["수단"],
                        "place": common_values["en"]["장소"], "purpose": common_values["en"]["목적"],
                        "result": common_values["en"]["결과"]},
             "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                       "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
            {"template": "{actor} left for {place} by {means} at {time} for {purpose}.",
             "values": {"actor": common_values["en"]["행위자"], "place": common_values["en"]["장소"],
                        "means": common_values["en"]["수단"], "time": common_values["en"]["시간"],
                        "purpose": common_values["en"]["목적"]},
             "types": {"time": "extractive", "place": "extractive", "actor": "extractive",
                       "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive"}},
            {"template": "When {condition}, {actor} {result} {purpose} at {place} using {means}.",
             "values": {"condition": common_values["en"]["조건"], "actor": common_values["en"]["행위자"],
                        "result": common_values["en"]["결과"], "purpose": common_values["en"]["목적"],
                        "place": common_values["en"]["장소"], "means": common_values["en"]["수단"]},
             "types": {"time": "not_mentioned", "place": "extractive", "actor": "extractive",
                       "purpose": "abstractive", "means": "extractive", "condition": "extractive", "result": "abstractive"}},
        ],
    }

    # 다른 언어도 ko 패턴을 한국어 변수명으로 사용 (템플릿은 한국어 기반)
    if lang == "zh":
        patterns_by_lang["zh"] = patterns_by_lang["ko"]
    elif lang == "ja":
        patterns_by_lang["ja"] = patterns_by_lang["ko"]
    elif lang == "ru":
        patterns_by_lang["ru"] = patterns_by_lang["ko"]

    return patterns_by_lang.get(lang, patterns_by_lang["ko"])


def main():
    print("=" * 70)
    print("📈 주석 데이터 2,000개 이상으로 대폭 확장")
    print("=" * 70)

    total_new = 0
    for lang in ("ko", "en", "zh", "ja", "ru"):
        print(f"\n[{lang.upper()}] 처리 중...")
        items = load_existing(lang)

        # 러시아어 키 정규화
        if lang == "ru":
            items = [normalize_ru_keys(it) for it in items]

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
        if lang == "ru":
            items = [normalize_ru_keys(it) for it in items]
        result_count = count_result_set(items)
        grand_total += len(items)
        print(f"  {lang.upper()}: {len(items)}개, '결과' 설정={result_count}개 ({result_count/len(items)*100:.1f}%)")
    print(f"  총계: {grand_total}개")

    print("\n" + "=" * 70)
    print("✅ 데이터 확장 완료!")
    print("다음 단계: integrated_model_v2.py로 재학습 (정규화 강화)")
    print("=" * 70)


if __name__ == "__main__":
    main()
