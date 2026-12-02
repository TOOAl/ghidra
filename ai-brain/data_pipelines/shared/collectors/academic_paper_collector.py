"""학술 논문 데이터 수집기.

arXiv, 학술지 (ACL, EMNLP, NeurIPS 등), 최고 대학 연구를 수집하여
컴퓨터 언어 학습 데이터를 구성한다.

실제 논문 다운로드 및 메타데이터 수집은 사용자가 직접 수행해야 하며,
이 모듈은 수집된 데이터를 구조화하는 역할을 담당한다.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.shared.collectors.base_collector import ComputerLanguageCollector


class AcademicPaperCollector(ComputerLanguageCollector):
    """학술 논문 데이터 수집기."""

    SUPPORTED_VENUES = (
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

    def __init__(
        self,
        raw_data_dir: str,
        processed_data_dir: str,
    ) -> None:
        super().__init__(raw_data_dir, processed_data_dir)

    def collect(self, source_info: dict) -> list[dict]:
        """
        학술 논문 원천 데이터를 수집한다.

        Args:
            source_info: {
                "title": str,
                "authors": list[str],
                "venue": str,
                "year": int,
                "url": str,
                "doi": str,
                "arxiv_id": str,
                "university": str,
                "field": str,
                "raw_file_path": str,  # 수집된 논문 원문 또는 메타데이터 파일
                "abstract": str,
                "key_findings": list[str],
                "methodology": str,
                "datasets_used": list[str],
                "metrics": dict,
                "code_available": bool,
                "code_url": str,
                "tags": list[str],
                "relevance_score": float,
            }

        Returns:
            수집된 항목 리스트
        """
        raw_file_path = source_info.get("raw_file_path")
        items = []

        if raw_file_path and os.path.exists(raw_file_path):
            with open(raw_file_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

            # 단일 논문 또는 리스트 형태 지원
            entries = raw_data if isinstance(raw_data, list) else [raw_data]

            for idx, entry in enumerate(entries):
                item = {
                    "item_id": f"paper_{idx:04d}_{entry.get('year', 0)}",
                    "source_id": f"paper_{entry.get('arxiv_id', entry.get('doi', 'unknown'))}",
                    "title": entry.get("title", ""),
                    "abstract": entry.get("abstract", source_info.get("abstract", "")),
                    "full_text_path": raw_file_path,
                    "key_findings": entry.get(
                        "key_findings", source_info.get("key_findings", [])
                    ),
                    "methodology": entry.get(
                        "methodology", source_info.get("methodology")
                    ),
                    "datasets_used": entry.get(
                        "datasets_used", source_info.get("datasets_used", [])
                    ),
                    "metrics": entry.get(
                        "metrics", source_info.get("metrics", {})
                    ),
                    "code_available": entry.get(
                        "code_available", source_info.get("code_available", False)
                    ),
                    "code_url": entry.get(
                        "code_url", source_info.get("code_url")
                    ),
                    "tags": entry.get(
                        "tags", source_info.get("tags", [])
                    ),
                    "relevance_score": entry.get(
                        "relevance_score", source_info.get("relevance_score")
                    ),
                    "created_at": self._now(),
                }
                if self.validate(item):
                    items.append(item)

        self.save_raw(items, "academic_papers")
        self.log_collection(
            "academic_papers",
            len(items),
            len(items),
            f"venue: {source_info.get('venue', 'unknown')}, year: {source_info.get('year', 'unknown')}",
        )
        return items

    def validate(self, item: dict) -> bool:
        if not super().validate(item):
            return False
        # relevance_score가 있으면 0-1 사이여야 함
        if item.get("relevance_score") is not None:
            score = item["relevance_score"]
            if not (0.0 <= score <= 1.0):
                return False
        return True

    @staticmethod
    def _now() -> str:
        from datetime import datetime

        return datetime.now().isoformat()

    def get_supported_venues(self) -> tuple[str, ...]:
        return self.SUPPORTED_VENUES

    def get_top_universities(self) -> tuple[str, ...]:
        return self.TOP_UNIVERSITIES


def create_paper_collector(
    raw_data_dir: str,
    processed_data_dir: str,
) -> AcademicPaperCollector:
    return AcademicPaperCollector(raw_data_dir, processed_data_dir)
