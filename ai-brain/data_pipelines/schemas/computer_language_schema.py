"""컴퓨터 언어 학습 데이터 스키마.

최근 논문, 학술지, 전세계 최고 대학의 연구 및 실험 논문을 바탕으로
구조화된 연구 데이터를 정의한다.

두 파이프라인은 완전히 분리되어 저장되고 독립적으로 운영된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ComputerLanguageSource:
    """컴퓨터 언어 원천 데이터 소스 메타데이터."""

    source_id: str
    source_type: str  # "arxiv_paper", "journal_article", "university_research", "conference_paper"
    title: str
    authors: list[str] = field(default_factory=list)
    venue: Optional[str] = None  # ACL, EMNLP, NeurIPS, ICML, ICLR 등
    year: Optional[int] = None
    url: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    university: Optional[str] = None  # MIT, Stanford, CMU, KAIST 등
    field: Optional[str] = None  # NLP, Machine Learning, AI, etc.
    collected_at: str = ""


@dataclass
class ComputerLanguageItem:
    """컴퓨터 언어 학습 아이템 (단일 논문/연구)."""

    item_id: str
    source_id: str  # ComputerLanguageSource.source_id 참조
    title: str
    abstract: str
    full_text_path: Optional[str] = None  # 원문 파일 경로
    key_findings: list[str] = field(default_factory=list)
    methodology: Optional[str] = None
    datasets_used: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)  # 정확도, F1, PPL 등
    code_available: bool = False
    code_url: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    relevance_score: Optional[float] = None  # 우리 프로젝트와의 관련성 (0-1)
    created_at: str = ""


@dataclass
class UniversityResearch:
    """최고 대학 연구 정보."""

    university_id: str
    university_name: str
    country: str
    research_group: Optional[str] = None  # CSAIL, AI Lab, NLP Lab 등
    focus_areas: list[str] = field(default_factory=list)
    notable_papers: list[str] = field(default_factory=list)
    collaboration_potential: Optional[str] = None


COMPUTER_LANGUAGE_SCHEMA_VERSION = "1.0.0"

SUPPORTED_SOURCE_TYPES = (
    "arxiv_paper",
    "journal_article",
    "university_research",
    "conference_paper",
)

TOP_UNIVERSITIES = (
    "MIT",
    "Stanford",
    "Carnegie Mellon University",
    "UC Berkeley",
    "University of Cambridge",
    "University of Oxford",
    "KAIST",
    "Seoul National University",
    "Tsinghua University",
    "University of Tokyo",
)

MAJOR_VENUES = (
    "ACL",
    "EMNLP",
    "NAACL",
    "NeurIPS",
    "ICML",
    "ICLR",
    "AAAI",
    "IJCAI",
    "COLING",
    "Transactions of the ACL",
)
