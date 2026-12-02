"""인간 언어 학습 데이터 스키마.

국가 공인 언어 시험, 교육 기관 커리큘럼, 교과서 등을 바탕으로
구조화된 학습 데이터를 정의한다.

두 파이프라인은 완전히 분리되어 저장되고 독립적으로 운영된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


def _now() -> str:
    return datetime.now().isoformat()


@dataclass
class HumanLanguageSource:
    """인간 언어 원천 데이터 소스 메타데이터."""

    source_id: str
    country: str  # KR, US, CN, JP, RU 등
    language: str  # ko, en, zh, ja, ru 등
    source_type: str  # "certification_exam", "curriculum", "textbook"
    institution: str  # 주관 기관 (예: 국립국어원, College Board 등)
    exam_name: Optional[str] = None  # TOPIK, HSK, JLPT, SAT, TOEFL 등
    level: Optional[str] = None  # 초급, 중급, 고급 / A1-C2 등
    year: Optional[int] = None
    url: Optional[str] = None
    collected_at: str = ""


@dataclass
class HumanLanguageItem:
    """인간 언어 학습 아이템 (단일 문장/문제)."""

    item_id: str
    source_id: str  # HumanLanguageSource.source_id 참조
    language: str
    text: str  # 원문
    difficulty_level: str  # 1-5 또는 A1-C2
    variable_type: Optional[str] = None  # 시간, 장소, 행위자, 목적, 수단, 조건, 결과
    expected_answer: Optional[str] = None  # 정답 (시험 문제인 경우)
    explanation: Optional[str] = None  # 해설
    tags: list[str] = field(default_factory=list)
    created_at: str = ""


@dataclass
class HumanLanguageCurriculum:
    """교육 기관 커리큘럼 정보."""

    curriculum_id: str
    country: str
    language: str
    institution: str
    grade_level: str  # 초등, 중등, 고등, 대학
    semester: Optional[str] = None
    learning_objectives: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    textbooks: list[str] = field(default_factory=list)


HUMAN_LANGUAGE_SCHEMA_VERSION = "1.0.0"

SUPPORTED_LANGUAGES = ("ko", "en", "zh", "ja", "ru")
SUPPORTED_COUNTRIES = ("KR", "US", "CN", "JP", "RU")
SUPPORTED_SOURCE_TYPES = ("certification_exam", "curriculum", "textbook")
