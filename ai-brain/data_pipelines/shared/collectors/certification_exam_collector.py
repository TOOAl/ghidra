"""국가 공인 언어 시험 데이터 수집기.

한국어 TOPIK, 영어 SAT/TOEFL, 중국어 HSK, 일본어 JLPT, 러시아어 TORFL 등
국가 공인 언어 시험에서 문제를 수집하여 학습 데이터로 변환한다.

실제 웹 스크래핑은 사용자가 직접 수행해야 하며, 이 모듈은
수집된 원시 데이터를 구조화하는 역할을 담당한다.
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

from data_pipelines.shared.collectors.base_collector import HumanLanguageCollector


class CertificationExamCollector(HumanLanguageCollector):
    """국가 공인 언어 시험 데이터 수집기."""

    # 지원 시험 목록
    SUPPORTED_EXAMS = {
        "ko": {
            "TOPIK": {"country": "KR", "institution": "국립국어원"},
            "KLPT": {"country": "KR", "institution": "한국어능력시험"},
        },
        "en": {
            "SAT": {"country": "US", "institution": "College Board"},
            "TOEFL": {"country": "US", "institution": "ETS"},
            "GRE": {"country": "US", "institution": "ETS"},
            "IELTS": {"country": "UK", "institution": "British Council"},
        },
        "zh": {
            "HSK": {"country": "CN", "institution": "한커오 (Hanban)"},
            "HSKK": {"country": "CN", "institution": "한커오 (Hanban)"},
        },
        "ja": {
            "JLPT": {"country": "JP", "institution": "일본국제교류기금"},
        },
        "ru": {
            "TORFL": {"country": "RU", "institution": "러시아 교육과학부"},
        },
    }

    def __init__(
        self,
        raw_data_dir: str,
        processed_data_dir: str,
    ) -> None:
        super().__init__(raw_data_dir, processed_data_dir)

    def collect(self, source_info: dict) -> list[dict]:
        """
        시험 문제 원천 데이터를 수집한다.

        Args:
            source_info: {
                "language": str,       # ko, en, zh, ja, ru
                "exam_name": str,      # TOPIK, SAT, HSK 등
                "level": str,          # 난이도
                "year": int,           # 연도
                "raw_file_path": str,  # 수집된 원시 파일 경로
            }

        Returns:
            수집된 항목 리스트
        """
        language = source_info.get("language")
        exam_name = source_info.get("exam_name")
        raw_file_path = source_info.get("raw_file_path")

        if not language or not exam_name:
            raise ValueError("language와 exam_name이 필요합니다.")

        if language not in self.SUPPORTED_EXAMS:
            raise ValueError(f"지원하지 않는 언어: {language}")
        if exam_name not in self.SUPPORTED_EXAMS[language]:
            raise ValueError(f"지원하지 않는 시험: {exam_name} (언어: {language})")

        # 원시 파일에서 데이터 로드 (사용자가 직접 수집한 파일)
        items = []
        if raw_file_path and os.path.exists(raw_file_path):
            with open(raw_file_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

            for idx, entry in enumerate(raw_data):
                item = {
                    "item_id": f"{exam_name}_{language}_{source_info.get('year', 0)}_{idx:04d}",
                    "source_id": f"{exam_name}_{language}",
                    "language": language,
                    "text": entry.get("text", ""),
                    "difficulty_level": source_info.get("level", "unknown"),
                    "variable_type": entry.get("variable_type"),
                    "expected_answer": entry.get("answer"),
                    "explanation": entry.get("explanation"),
                    "tags": entry.get("tags", [exam_name, language]),
                    "created_at": self._now(),
                }
                if self.validate(item):
                    items.append(item)

        self.save_raw(items, f"{exam_name}_{language}")
        self.log_collection(
            f"{exam_name}_{language}",
            len(items),
            len(items),
            f"시험: {exam_name}, 언어: {language}",
        )
        return items

    def validate(self, item: dict) -> bool:
        if not super().validate(item):
            return False
        if item["language"] not in self.SUPPORTED_EXAMS:
            return False
        return True

    @staticmethod
    def _now() -> str:
        from datetime import datetime

        return datetime.now().isoformat()

    def get_supported_exams(self) -> dict:
        """지원 시험 목록을 반환한다."""
        return self.SUPPORTED_EXAMS


def create_exam_collector(
    raw_data_dir: str,
    processed_data_dir: str,
) -> CertificationExamCollector:
    return CertificationExamCollector(raw_data_dir, processed_data_dir)
