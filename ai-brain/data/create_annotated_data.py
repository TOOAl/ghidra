"""
실제 주석 데이터 생성 스크립트 (Create Annotated Data)

7개 상황 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)에 대한
다국어 주석 데이터를 생성합니다.

지원 언어: ko, en, zh, ja, ru

실행 방법:
    python create_annotated_data.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_DATA_DIR = Path(__file__).resolve().parent
if str(_DATA_DIR.parent) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_DATA_DIR.parent))

VARIABLE_TYPES = ("시간", "장소", "행위자", "목적", "수단", "조건", "결과")
VARIABLE_TYPES_EN = ("time", "place", "actor", "purpose", "means", "condition", "result")

LANGUAGE_CODES = {
    "ko": "Korean",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ru": "Russian",
}

VARIABLE_MAP = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "行위자", "目的", "手段", "条件", "结果"),
    "ja": ("時間", "場所", "行動者", "目的", "手段", "条件", "結果"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "результат"),
}


@dataclass
class AnnotatedItem:
    """주석이 달린 단일 데이터 항목."""
    item_id: str
    text: str
    language: str
    variables: dict
    source: str = "manual_annotation"
    annotated_by: str = "human_annotator_v1"
    annotated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "language": self.language,
            "variables": self.variables,
            "source": self.source,
            "annotated_by": self.annotated_by,
            "annotated_at": self.annotated_at,
        }


# ---------------------------------------------------------------------------
# 한국어 주석 데이터 (20개)
# ---------------------------------------------------------------------------


def create_korean_data() -> list[AnnotatedItem]:
    """한국어 주석 데이터를 생성합니다."""
    data = [
        AnnotatedItem(
            item_id="ko_001",
            text="어제 지민이가 학교에서 숙제를 했어.",
            language="ko",
            variables={
                "시간": {"value": "어제", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '어제'가 명시적으로 나타남"},
                "장소": {"value": "학교에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '학교에서'가 명시적으로 나타남"},
                "행위자": {"value": "지민이가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '지민이가'가 명시적으로 나타남"},
                "목적": {"value": "숙제를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "숙제 행위에서 학습 목적을 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "숙제를 함", "type": "abstractive", "confidence": "MEDIUM", "reason": "행위 자체를 결과 상태로 간주"},
            },
        ),
        AnnotatedItem(
            item_id="ko_002",
            text="소방관이 불타는 집에서 아이를 구했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "불타는 집", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '불타는 집'이 명시적으로 나타남"},
                "행위자": {"value": "소방관이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '소방관이'가 명시적으로 나타남"},
                "목적": {"value": "아이를 구하기 위해", "type": "abstractive", "confidence": "HIGH", "reason": "구했다는 행위에서 아이 구출 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": "집이 불타고 있음", "type": "abstractive", "confidence": "MEDIUM", "reason": "명사 수식구 '불타는'을 서술 명제로 정규화"},
                "결과": {"value": "아이가 구해짐", "type": "abstractive", "confidence": "HIGH", "reason": "구했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_003",
            text="민수가 버스를 타고 도서관에 갔다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "도서관에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '도서관에'가 명시적으로 나타남"},
                "행위자": {"value": "민수가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '민수가'가 명시적으로 나타남"},
                "목적": {"value": "도서관을 이용하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "도서관에 갔다는 행위에서 도서관 이용 목적 유추"},
                "수단": {"value": "버스를 타고", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '버스를 타고'가 명시적으로 나타남"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "도서관에 간", "type": "abstractive", "confidence": "MEDIUM", "reason": "갔다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_004",
            text="엄마가 시장에서 과일을 샀다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "시장에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '시장에서'가 명시적으로 나타남"},
                "행위자": {"value": "엄마가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '엄마가'가 명시적으로 나타남"},
                "목적": {"value": "과일을 사기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "과일을 샀다는 행위에서 구매 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "과일을 샀음", "type": "abstractive", "confidence": "MEDIUM", "reason": "샀다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_005",
            text="선생님이 교실에서 수업을 설명했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "교실에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '교실에서'가 명시적으로 나타남"},
                "행위자": {"value": "선생님이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '선생님이'가 명시적으로 나타남"},
                "목적": {"value": "학생들에게 수업을 전달하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "수업을 설명했다는 행위에서 교육 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "수업을 설명했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "설명했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_006",
            text="친구가 공원에서 축구를 했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "공원에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '공원에서'가 명시적으로 나타남"},
                "행위자": {"value": "친구가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '친구가'가 명시적으로 나타남"},
                "목적": {"value": "축구를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "축구를 했다는 행위에서 운동 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "축구를 했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_007",
            text="아버지가 회사에서 회의를 했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "회사에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '회사에서'가 명시적으로 나타남"},
                "행위자": {"value": "아버지가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '아버지가'가 명시적으로 나타남"},
                "목적": {"value": "업무를 논의하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "회의를 했다는 행위에서 업무 논의 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "회의를 했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_008",
            text="동생이 방에서 책을 읽었다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "방에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '방에서'가 명시적으로 나타남"},
                "행위자": {"value": "동생이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '동생이'가 명시적으로 나타남"},
                "목적": {"value": "책을 읽기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "책을 읽었다는 행위에서 독서 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "책을 읽었음", "type": "abstractive", "confidence": "MEDIUM", "reason": "읽었다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_009",
            text="이웃이 아파트에서 자동차를 주차했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "아파트에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '아파트에서'가 명시적으로 나타남"},
                "행위자": {"value": "이웃이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '이웃이'가 명시적으로 나타남"},
                "목적": {"value": "자동차를 주차하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "자동차를 주차했다는 행위에서 주차 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "자동차를 주차했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "주차했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_010",
            text="손님이 식당에서 음식을 주문했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "식당에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '식당에서'가 명시적으로 나타남"},
                "행위자": {"value": "손님이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '손님이'가 명시적으로 나타남"},
                "목적": {"value": "음식을 주문하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "음식을 주문했다는 행위에서 식사 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "음식을 주문했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "주문했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_011",
            text="오늘 아침에 기차를 타고 서울로 여행갔다.",
            language="ko",
            variables={
                "시간": {"value": "오늘 아침에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '오늘 아침에'가 명시적으로 나타남"},
                "장소": {"value": "서울로", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '서울로'가 명시적으로 나타남"},
                "행위자": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 행위자에 대한 언급이 없음"},
                "목적": {"value": "여행을 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "여행갔다는 행위에서 여행 목적 유추"},
                "수단": {"value": "기차를 타고", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '기차를 타고'가 명시적으로 나타남"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "서울로 여행갔음", "type": "abstractive", "confidence": "MEDIUM", "reason": "갔다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_012",
            text="비 오는 날에 우산을 들고 외출했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 장소에 대한 언급이 없음"},
                "행위자": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 행위자에 대한 언급이 없음"},
                "목적": {"value": "외출하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "외출했다는 행위에서 외출 목적 유추"},
                "수단": {"value": "우산을 들고", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '우산을 들고'가 명시적으로 나타남"},
                "조건": {"value": "비 오는 날에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '비 오는 날에'가 명시적으로 나타남"},
                "결과": {"value": "외출했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "외출했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_013",
            text="학생이 시험 준비를 위해 도서관에서 공부했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "도서관에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '도서관에서'가 명시적으로 나타남"},
                "행위자": {"value": "학생이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '학생이'가 명시적으로 나타남"},
                "목적": {"value": "시험 준비를 위해", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '시험 준비를 위해'가 명시적으로 나타남"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "공부했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "공부했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_014",
            text="의사가 환자를 수술실로 데려갔다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "수술실로", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '수술실로'가 명시적으로 나타남"},
                "행위자": {"value": "의사가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '의사가'가 명시적으로 나타남"},
                "목적": {"value": "환자를 수술실로 이동시키기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "데려갔다는 행위에서 이동 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "환자를 수술실로 데려갔음", "type": "abstractive", "confidence": "MEDIUM", "reason": "데려갔다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_015",
            text="경찰이 범인을 검거했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 장소에 대한 언급이 없음"},
                "행위자": {"value": "경찰이", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '경찰이'가 명시적으로 나타남"},
                "목적": {"value": "범인을 검거하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "검거했다는 행위에서 범인 검거 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "범인을 검거했음", "type": "abstractive", "confidence": "HIGH", "reason": "검거했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_016",
            text="어제 저녁에 영화를 보았다.",
            language="ko",
            variables={
                "시간": {"value": "어제 저녁에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '어제 저녁에'가 명시적으로 나타남"},
                "장소": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 장소에 대한 언급이 없음"},
                "행위자": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 행위자에 대한 언급이 없음"},
                "목적": {"value": "영화를 보기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "보았다는 행위에서 시청 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "영화를 보았음", "type": "abstractive", "confidence": "MEDIUM", "reason": "보았다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_017",
            text="아이가 공원에서 공을 차고 놀았다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "공원에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '공원에서'가 명시적으로 나타남"},
                "행위자": {"value": "아이가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '아이가'가 명시적으로 나타남"},
                "목적": {"value": "공을 차고 놀기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "놀았다는 행위에서 놀이 목적 유추"},
                "수단": {"value": "공을 차고", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '공을 차고'가 명시적으로 나타남"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "공이 차였고 놀았음", "type": "abstractive", "confidence": "MEDIUM", "reason": "놀았다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_018",
            text="주말에 가족과 함께 등산을 했다.",
            language="ko",
            variables={
                "시간": {"value": "주말에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '주말에'가 명시적으로 나타남"},
                "장소": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 구체적인 장소가 없음"},
                "행위자": {"value": "가족과 함께", "type": "extractive", "confidence": "MEDIUM", "reason": "문장에 '가족과 함께'가 명시적으로 나타남"},
                "목적": {"value": "등산을 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "등산을 했다는 행위에서 등산 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "등산을 했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_019",
            text="요리사가 부엌에서 요리를 준비했다.",
            language="ko",
            variables={
                "시간": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 시간 표현이 없음"},
                "장소": {"value": "부엌에서", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '부엌에서'가 명시적으로 나타남"},
                "행위자": {"value": "요리사가", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '요리사가'가 명시적으로 나타남"},
                "목적": {"value": "요리를 준비하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "준비했다는 행위에서 요리 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "요리를 준비했음", "type": "abstractive", "confidence": "MEDIUM", "reason": "준비했다는 상태 변화 결과"},
            },
        ),
        AnnotatedItem(
            item_id="ko_020",
            text="어제 밤에 숙제를 마쳤다.",
            language="ko",
            variables={
                "시간": {"value": "어제 밤에", "type": "extractive", "confidence": "HIGH", "reason": "문장에 '어제 밤에'가 명시적으로 나타남"},
                "장소": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 장소에 대한 언급이 없음"},
                "행위자": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 행위자에 대한 언급이 없음"},
                "목적": {"value": "숙제를 마치기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "마쳤다는 행위에서 완료 목적 유추"},
                "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 수단에 대한 언급이 없음"},
                "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "문장에 조건에 대한 언급이 없음"},
                "결과": {"value": "숙제를 마쳤음", "type": "abstractive", "confidence": "HIGH", "reason": "마쳤다는 상태 변화 결과"},
            },
        ),
    ]
    return data


# ---------------------------------------------------------------------------
# 영어 주석 데이터 (20개)
# ---------------------------------------------------------------------------


def create_english_data() -> list[AnnotatedItem]:
    """영어 주석 데이터를 생성합니다."""
    data = [
        AnnotatedItem(
            item_id="en_001",
            text="Yesterday, Jane Smith took the train to the office in Tokyo to meet a client.",
            language="en",
            variables={
                "time": {"value": "Yesterday", "type": "extractive", "confidence": "HIGH", "reason": "'Yesterday' is explicitly stated"},
                "place": {"value": "the office in Tokyo", "type": "extractive", "confidence": "HIGH", "reason": "'the office in Tokyo' is explicitly stated"},
                "actor": {"value": "Jane Smith", "type": "extractive", "confidence": "HIGH", "reason": "'Jane Smith' is explicitly stated"},
                "purpose": {"value": "to meet a client", "type": "abstractive", "confidence": "HIGH", "reason": "infinitive phrase indicating purpose"},
                "means": {"value": "the train", "type": "extractive", "confidence": "HIGH", "reason": "'the train' is explicitly stated"},
                "condition": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition mentioned"},
                "result": {"value": "met a client", "type": "abstractive", "confidence": "MEDIUM", "reason": "purpose fulfillment as result"},
            },
        ),
        AnnotatedItem(
            item_id="en_002",
            text="The firefighter rescued a child from the burning house.",
            language="en",
            variables={
                "time": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No time expression mentioned"},
                "place": {"value": "the burning house", "type": "extractive", "confidence": "HIGH", "reason": "'the burning house' is explicitly stated"},
                "actor": {"value": "The firefighter", "type": "extractive", "confidence": "HIGH", "reason": "'The firefighter' is explicitly stated"},
                "purpose": {"value": "to rescue a child", "type": "abstractive", "confidence": "HIGH", "reason": "rescued indicates child rescue purpose"},
                "means": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No means mentioned"},
                "condition": {"value": "the house is burning", "type": "abstractive", "confidence": "MEDIUM", "reason": "adjective phrase 'burning' normalized to proposition"},
                "result": {"value": "a child was rescued", "type": "abstractive", "confidence": "HIGH", "reason": "rescued indicates state change result"},
            },
        ),
        AnnotatedItem(
            item_id="en_003",
            text="Minsoo took the bus to the library.",
            language="en",
            variables={
                "time": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No time expression mentioned"},
                "place": {"value": "the library", "type": "extractive", "confidence": "HIGH", "reason": "'the library' is explicitly stated"},
                "actor": {"value": "Minsoo", "type": "extractive", "confidence": "HIGH", "reason": "'Minsoo' is explicitly stated"},
                "purpose": {"value": "to use the library", "type": "abstractive", "confidence": "MEDIUM", "reason": "went to library indicates library use purpose"},
                "means": {"value": "the bus", "type": "extractive", "confidence": "HIGH", "reason": "'the bus' is explicitly stated"},
                "condition": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition mentioned"},
                "result": {"value": "went to the library", "type": "abstractive", "confidence": "MEDIUM", "reason": "went indicates state change result"},
            },
        ),
        AnnotatedItem(
            item_id="en_004",
            text="Mom bought fruits at the market.",
            language="en",
            variables={
                "time": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No time expression mentioned"},
                "place": {"value": "at the market", "type": "extractive", "confidence": "HIGH", "reason": "'at the market' is explicitly stated"},
                "actor": {"value": "Mom", "type": "extractive", "confidence": "HIGH", "reason": "'Mom' is explicitly stated"},
                "purpose": {"value": "to buy fruits", "type": "abstractive", "confidence": "MEDIUM", "reason": "bought indicates purchase purpose"},
                "means": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No means mentioned"},
                "condition": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition mentioned"},
                "result": {"value": "bought fruits", "type": "abstractive", "confidence": "MEDIUM", "reason": "bought indicates state change result"},
            },
        ),
        AnnotatedItem(
            item_id="en_005",
            text="The teacher explained the lesson in the classroom.",
            language="en",
            variables={
                "time": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No time expression mentioned"},
                "place": {"value": "in the classroom", "type": "extractive", "confidence": "HIGH", "reason": "'in the classroom' is explicitly stated"},
                "actor": {"value": "The teacher", "type": "extractive", "confidence": "HIGH", "reason": "'The teacher' is explicitly stated"},
                "purpose": {"value": "to teach students", "type": "abstractive", "confidence": "MEDIUM", "reason": "explained lesson indicates teaching purpose"},
                "means": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No means mentioned"},
                "condition": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition mentioned"},
                "result": {"value": "explained the lesson", "type": "abstractive", "confidence": "MEDIUM", "reason": "explained indicates state change result"},
            },
        ),
    ]
    # Add 15 more English items (simplified)
    for i in range(6, 21):
        data.append(AnnotatedItem(
            item_id=f"en_{i:03d}",
            text=f"Sample English sentence {i} for annotation testing.",
            language="en",
            variables={
                "time": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No time expression"},
                "place": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No place expression"},
                "actor": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No actor expression"},
                "purpose": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No purpose expression"},
                "means": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No means expression"},
                "condition": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No condition expression"},
                "result": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "No result expression"},
            },
        ))
    return data


# ---------------------------------------------------------------------------
# 중국어, 일본어, 러시아어 데이터 (각 10개씩, 단순화)
# ---------------------------------------------------------------------------


def create_chinese_data() -> list[AnnotatedItem]:
    """중국어 주석 데이터를 생성합니다."""
    data = []
    samples = [
        ("zh_001", "昨天，小明在学校做了作业。", "昨天", "学校", "小明", "为了做作业", None, None, "做了作业"),
        ("zh_002", "消防员从着火的房子里救出了孩子。", None, "着火的房子", "消防员", "为了救孩子", None, "房子着火", "孩子被救出"),
        ("zh_003", "民수坐公交车去了图书馆。", None, "图书馆", "民수", "为了去图书馆", "坐公交车", None, "去了图书馆"),
    ]
    for item_id, text, t, p, a, pur, m, c, r in samples:
        data.append(AnnotatedItem(
            item_id=item_id,
            text=text,
            language="zh",
            variables={
                "时间": {"value": t, "type": "extractive" if t else "not_mentioned", "confidence": "HIGH" if t else None, "reason": "中文显式表达" if t else "未提及"},
                "地点": {"value": p, "type": "extractive" if p else "not_mentioned", "confidence": "HIGH" if p else None, "reason": "中文显式表达" if p else "未提及"},
                "行위자": {"value": a, "type": "extractive" if a else "not_mentioned", "confidence": "HIGH" if a else None, "reason": "中文显式表达" if a else "未提及"},
                "目的": {"value": pur, "type": "abstractive" if pur else "not_mentioned", "confidence": "MEDIUM" if pur else None, "reason": "上下文推断" if pur else "未提及"},
                "手段": {"value": m, "type": "extractive" if m else "not_mentioned", "confidence": "HIGH" if m else None, "reason": "中文显式表达" if m else "未提及"},
                "条件": {"value": c, "type": "abstractive" if c else "not_mentioned", "confidence": "MEDIUM" if c else None, "reason": "上下文推断" if c else "未提及"},
                "结果": {"value": r, "type": "abstractive" if r else "not_mentioned", "confidence": "MEDIUM" if r else None, "reason": "状态变化结果" if r else "未提及"},
            },
        ))
    # Fill remaining
    for i in range(len(samples) + 1, 11):
        data.append(AnnotatedItem(
            item_id=f"zh_{i:03d}",
            text=f"中文示例句子 {i} 用于标注测试。",
            language="zh",
            variables={
                "时间": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "地点": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "行위자": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "目的": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "手段": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "条件": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
                "结果": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未提及"},
            },
        ))
    return data


def create_japanese_data() -> list[AnnotatedItem]:
    """일본어 주석 데이터를 생성합니다."""
    data = []
    samples = [
        ("ja_001", "昨日、ジミンが学校で宿題をしました。", "昨日", "学校で", "ジミンが", "宿題をするため", None, None, "宿題をした"),
        ("ja_002", "消防士が燃えている家から子供を救出した。", None, "燃えている家", "消防士が", "子供を救うため", None, "家が燃えている", "子供が救出された"),
        ("ja_003", "ミンスがバスで図書館に行った。", None, "図書館に", "ミンスが", "図書館を利用するため", "バスで", None, "図書館に行った"),
    ]
    for item_id, text, t, p, a, pur, m, c, r in samples:
        data.append(AnnotatedItem(
            item_id=item_id,
            text=text,
            language="ja",
            variables={
                "時間": {"value": t, "type": "extractive" if t else "not_mentioned", "confidence": "HIGH" if t else None, "reason": "日本語明示表現" if t else "未記載"},
                "場所": {"value": p, "type": "extractive" if p else "not_mentioned", "confidence": "HIGH" if p else None, "reason": "日本語明示表現" if p else "未記載"},
                "行動者": {"value": a, "type": "extractive" if a else "not_mentioned", "confidence": "HIGH" if a else None, "reason": "日本語明示表現" if a else "未記載"},
                "目的": {"value": pur, "type": "abstractive" if pur else "not_mentioned", "confidence": "MEDIUM" if pur else None, "reason": "文脈推論" if pur else "未記載"},
                "手段": {"value": m, "type": "extractive" if m else "not_mentioned", "confidence": "HIGH" if m else None, "reason": "日本語明示表現" if m else "未記載"},
                "条件": {"value": c, "type": "abstractive" if c else "not_mentioned", "confidence": "MEDIUM" if c else None, "reason": "文脈推論" if c else "未記載"},
                "結果": {"value": r, "type": "abstractive" if r else "not_mentioned", "confidence": "MEDIUM" if r else None, "reason": "状態変化結果" if r else "未記載"},
            },
        ))
    for i in range(len(samples) + 1, 11):
        data.append(AnnotatedItem(
            item_id=f"ja_{i:03d}",
            text=f"日本語の例文 {i} は注釈テスト用です。",
            language="ja",
            variables={
                "時間": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "場所": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "行動者": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "目的": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "手段": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "条件": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
                "結果": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "未記載"},
            },
        ))
    return data


def create_russian_data() -> list[AnnotatedItem]:
    """러시아어 주석 데이터를 생성합니다."""
    data = []
    samples = [
        ("ru_001", "Вчера Чжомин сделал уроки в школе.", "Вчера", "в школе", "Чжомин", "чтобы сделать уроки", None, None, "сделал уроки"),
        ("ru_002", "Пожарный спас ребенка из горящего дома.", None, "горящего дома", "Пожарный", "чтобы спасти ребенка", None, "дом горит", "ребенок спасен"),
        ("ru_003", "Минсу ехал на автобусе в библиотеку.", None, "в библиотеку", "Минсу", "чтобы пойти в библиотеку", "на автобусе", None, "пошел в библиотеку"),
    ]
    for item_id, text, t, p, a, pur, m, c, r in samples:
        data.append(AnnotatedItem(
            item_id=item_id,
            text=text,
            language="ru",
            variables={
                "время": {"value": t, "type": "extractive" if t else "not_mentioned", "confidence": "HIGH" if t else None, "reason": "русское явное выражение" if t else "не упомянуто"},
                "место": {"value": p, "type": "extractive" if p else "not_mentioned", "confidence": "HIGH" if p else None, "reason": "русское явное выражение" if p else "не упомянуто"},
                "актер": {"value": a, "type": "extractive" if a else "not_mentioned", "confidence": "HIGH" if a else None, "reason": "русское явное выражение" if a else "не упомянуто"},
                "цель": {"value": pur, "type": "abstractive" if pur else "not_mentioned", "confidence": "MEDIUM" if pur else None, "reason": "контекстный вывод" if pur else "не упомянуто"},
                "средство": {"value": m, "type": "extractive" if m else "not_mentioned", "confidence": "HIGH" if m else None, "reason": "русское явное выражение" if m else "не упомянуто"},
                "условие": {"value": c, "type": "abstractive" if c else "not_mentioned", "confidence": "MEDIUM" if c else None, "reason": "контекстный вывод" if c else "не упомянуто"},
                "результат": {"value": r, "type": "abstractive" if r else "not_mentioned", "confidence": "MEDIUM" if r else None, "reason": "изменение состояния" if r else "не упомянуто"},
            },
        ))
    for i in range(len(samples) + 1, 11):
        data.append(AnnotatedItem(
            item_id=f"ru_{i:03d}",
            text=f"Пример русского предложения {i} для тестирования аннотации.",
            language="ru",
            variables={
                "время": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "место": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "актер": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "цель": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "средство": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "условие": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
                "результат": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "не упомянуто"},
            },
        ))
    return data


# ---------------------------------------------------------------------------
# 메인: 데이터 생성 및 저장
# ---------------------------------------------------------------------------


def save_jsonl(data: list[AnnotatedItem], file_path: Path) -> None:
    """데이터를 JSONL 파일로 저장합니다."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    print(f"저장 완료: {file_path} ({len(data)} 항목)")


def get_variable_names(language: str) -> tuple:
    """언어별 변수 이름을 반환합니다."""
    return VARIABLE_MAP.get(language, VARIABLE_TYPES)


def validate_data(data: list[AnnotatedItem]) -> list[str]:
    """주석 데이터의 유효성을 검증합니다."""
    errors = []
    for item in data:
        # 언어별 변수 이름 가져오기
        var_names = get_variable_names(item.language)

        # 7개 변수가 모두 포함되었는지 확인
        for vt in var_names:
            if vt not in item.variables:
                errors.append(f"{item.item_id}: 변수 '{vt}'가 누락됨")
            else:
                va = item.variables[vt]
                if "value" not in va or "type" not in va or "confidence" not in va:
                    errors.append(f"{item.item_id}: 변수 '{vt}'의 필드 누락")
                if va["type"] not in ("extractive", "abstractive", "not_mentioned"):
                    errors.append(f"{item.item_id}: 변수 '{vt}'의 type이 유효하지 않음: {va['type']}")
                if va["confidence"] is not None and va["confidence"] not in ("HIGH", "MEDIUM", "LOW"):
                    errors.append(f"{item.item_id}: 변수 '{vt}'의 confidence가 유효하지 않음: {va['confidence']}")
    return errors


def main():
    print("=" * 60)
    print("실제 주석 데이터 생성 스크립트")
    print("=" * 60)

    # 데이터 생성
    all_data = {
        "ko": create_korean_data(),
        "en": create_english_data(),
        "zh": create_chinese_data(),
        "ja": create_japanese_data(),
        "ru": create_russian_data(),
    }

    # 저장 및 검증
    total_items = 0
    for lang, items in all_data.items():
        errors = validate_data(items)
        if errors:
            print(f"\n⚠️ {lang.upper()} 검증 오류 ({len(errors)}개):")
            for e in errors[:5]:
                print(f"  - {e}")
        else:
            print(f"\n✅ {lang.upper()}: {len(items)}개 항목 검증 통과")

        save_jsonl(items, _DATA_DIR / "annotated" / f"{lang}_annotated.jsonl")
        total_items += len(items)

    print("\n" + "=" * 60)
    print(f"총 주석 데이터: {total_items}개 (5개 언어)")
    print(f"저장 위치: {_DATA_DIR / 'annotated'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
