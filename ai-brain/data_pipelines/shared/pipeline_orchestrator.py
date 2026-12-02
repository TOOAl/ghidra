"""이중 데이터 파이프라인 오케스트레이터.

인간 언어 파이프라인과 컴퓨터 언어 파이프라인을 분리하여 관리한다.
각 파이프라인은 독립적으로 수집, 정제, 검증, 학습 데이터를 생성한다.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.schemas.human_language_schema import (
    HUMAN_LANGUAGE_SCHEMA_VERSION,
)
from data_pipelines.schemas.computer_language_schema import (
    COMPUTER_LANGUAGE_SCHEMA_VERSION,
)
from data_pipelines.shared.collectors.certification_exam_collector import (
    CertificationExamCollector,
    create_exam_collector,
)
from data_pipelines.shared.collectors.academic_paper_collector import (
    AcademicPaperCollector,
    create_paper_collector,
)


@dataclass
class PipelineStats:
    """파이프라인 실행 통계."""

    pipeline_type: str
    total_collected: int = 0
    total_valid: int = 0
    total_invalid: int = 0
    sources_processed: int = 0
    last_run: str = ""


class DualPipelineOrchestrator:
    """인간 언어 및 컴퓨터 언어 파이프라인을 통합 관리한다."""

    def __init__(self, base_data_dir: str = "ai-brain/data_pipelines") -> None:
        self.base_data_dir = Path(base_data_dir)

        # 인간 언어 파이프라인 경로
        self.human_raw_dir = self.base_data_dir / "human_language" / "sources"
        self.human_processed_dir = (
            self.base_data_dir / "human_language" / "processed"
        )

        # 컴퓨터 언어 파이프라인 경로
        self.computer_raw_dir = (
            self.base_data_dir / "computer_language" / "sources"
        )
        self.computer_processed_dir = (
            self.base_data_dir / "computer_language" / "processed"
        )

        # 디렉토리 생성
        for d in [
            self.human_raw_dir,
            self.human_processed_dir,
            self.computer_raw_dir,
            self.computer_processed_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # 수집기 인스턴스
        self.human_collector = CertificationExamCollector(
            str(self.human_raw_dir), str(self.human_processed_dir)
        )
        self.computer_collector = AcademicPaperCollector(
            str(self.computer_raw_dir), str(self.computer_processed_dir)
        )

        # 통계
        self.human_stats = PipelineStats(pipeline_type="human")
        self.computer_stats = PipelineStats(pipeline_type="computer")

    # ------------------------------------------------------------------
    # 인간 언어 파이프라인
    # ------------------------------------------------------------------

    def collect_human_exam(
        self,
        language: str,
        exam_name: str,
        level: str,
        year: int,
        raw_file_path: str,
    ) -> list[dict]:
        """
        인간 언어 시험 데이터를 수집한다.

        Args:
            language: ko, en, zh, ja, ru
            exam_name: TOPIK, SAT, HSK, JLPT, TORFL 등
            level: 난이도
            year: 연도
            raw_file_path: 수집된 원시 데이터 파일 경로

        Returns:
            수집된 항목 리스트
        """
        source_info = {
            "language": language,
            "exam_name": exam_name,
            "level": level,
            "year": year,
            "raw_file_path": raw_file_path,
        }

        items = self.human_collector.collect(source_info)
        self.human_stats.total_collected += len(items)
        self.human_stats.total_valid += len(items)
        self.human_stats.sources_processed += 1
        self.human_stats.last_run = self._now()

        print(
            f"[인간 언어] {exam_name} ({language}) 수집 완료: {len(items)}개 항목"
        )
        return items

    def get_human_supported_exams(self) -> dict:
        """지원하는 인간 언어 시험 목록을 반환한다."""
        return self.human_collector.get_supported_exams()

    # ------------------------------------------------------------------
    # 컴퓨터 언어 파이프라인
    # ------------------------------------------------------------------

    def collect_computer_paper(
        self,
        title: str,
        authors: list[str],
        venue: str,
        year: int,
        url: str,
        raw_file_path: str,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
        university: Optional[str] = None,
        field: Optional[str] = None,
        abstract: Optional[str] = None,
        key_findings: Optional[list[str]] = None,
        methodology: Optional[str] = None,
        datasets_used: Optional[list[str]] = None,
        metrics: Optional[dict] = None,
        code_available: bool = False,
        code_url: Optional[str] = None,
        tags: Optional[list[str]] = None,
        relevance_score: Optional[float] = None,
    ) -> list[dict]:
        """
        컴퓨터 언어 논문 데이터를 수집한다.

        Args:
            title: 논문 제목
            authors: 저자 목록
            venue: 게재지 (ACL, EMNLP, NeurIPS 등)
            year: 연도
            url: 논문 URL
            raw_file_path: 수집된 원시 데이터 파일 경로
            doi: DOI
            arxiv_id: arXiv ID
            university: 소속 대학
            field: 연구 분야
            abstract: 초록
            key_findings: 핵심 발견사항
            methodology: 방법론
            datasets_used: 사용 데이터셋
            metrics: 평가 지표
            code_available: 코드 공개 여부
            code_url: 코드 URL
            tags: 태그 목록
            relevance_score: 우리 프로젝트 관련성 (0-1)

        Returns:
            수집된 항목 리스트
        """
        source_info = {
            "title": title,
            "authors": authors,
            "venue": venue,
            "year": year,
            "url": url,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "university": university,
            "field": field,
            "abstract": abstract or "",
            "key_findings": key_findings or [],
            "methodology": methodology or "",
            "datasets_used": datasets_used or [],
            "metrics": metrics or {},
            "code_available": code_available,
            "code_url": code_url,
            "tags": tags or [],
            "relevance_score": relevance_score,
            "raw_file_path": raw_file_path,
        }

        items = self.computer_collector.collect(source_info)
        self.computer_stats.total_collected += len(items)
        self.computer_stats.total_valid += len(items)
        self.computer_stats.sources_processed += 1
        self.computer_stats.last_run = self._now()

        print(
            f"[컴퓨터 언어] {title} 수집 완료: {len(items)}개 항목"
        )
        return items

    def get_computer_supported_venues(self) -> tuple[str, ...]:
        """지원하는 학술지 목록을 반환한다."""
        return self.computer_collector.get_supported_venues()

    def get_computer_top_universities(self) -> tuple[str, ...]:
        """최고 대학 목록을 반환한다."""
        return self.computer_collector.get_top_universities()

    # ------------------------------------------------------------------
    # 통합 통계 및 상태
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """두 파이프라인의 통계를 반환한다."""
        return {
            "human_language": {
                "total_collected": self.human_stats.total_collected,
                "total_valid": self.human_stats.total_valid,
                "total_invalid": self.human_stats.total_invalid,
                "sources_processed": self.human_stats.sources_processed,
                "last_run": self.human_stats.last_run,
            },
            "computer_language": {
                "total_collected": self.computer_stats.total_collected,
                "total_valid": self.computer_stats.total_valid,
                "total_invalid": self.computer_stats.total_invalid,
                "sources_processed": self.computer_stats.sources_processed,
                "last_run": self.computer_stats.last_run,
            },
            "schema_versions": {
                "human": HUMAN_LANGUAGE_SCHEMA_VERSION,
                "computer": COMPUTER_LANGUAGE_SCHEMA_VERSION,
            },
        }

    def print_stats(self) -> None:
        """통계를 출력한다."""
        stats = self.get_stats()
        print("=" * 60)
        print("이중 데이터 파이프라인 통계")
        print("=" * 60)
        print(f"\n[인간 언어 파이프라인]")
        print(f"  수집 총계: {stats['human_language']['total_collected']}")
        print(f"  유효 항목: {stats['human_language']['total_valid']}")
        print(f"  처리 소스: {stats['human_language']['sources_processed']}")
        print(f"  마지막 실행: {stats['human_language']['last_run']}")
        print(f"\n[컴퓨터 언어 파이프라인]")
        print(f"  수집 총계: {stats['computer_language']['total_collected']}")
        print(f"  유효 항목: {stats['computer_language']['total_valid']}")
        print(f"  처리 소스: {stats['computer_language']['sources_processed']}")
        print(f"  마지막 실행: {stats['computer_language']['last_run']}")
        print(f"\n[스키마 버전]")
        print(f"  인간 언어: {stats['schema_versions']['human']}")
        print(f"  컴퓨터 언어: {stats['schema_versions']['computer']}")
        print("=" * 60)

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat()


def create_orchestrator(
    base_data_dir: str = "ai-brain/data_pipelines",
) -> DualPipelineOrchestrator:
    return DualPipelineOrchestrator(base_data_dir)
