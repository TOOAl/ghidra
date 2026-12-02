"""데이터 수집기 기본 클래스.

인간 언어 파이프라인과 컴퓨터 언어 파이프라인이 상속받아 사용한다.
각 수집기는 원천 데이터를 수집하여 처리 전 상태로 저장한다.
"""

from __future__ import annotations

import json
import os
import sys
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Optional

# 프로젝트 루트를 PYTHONPATH에 추가하여 절대 import 가능하게 함
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.schemas.human_language_schema import (
    HumanLanguageSource,
    HumanLanguageItem,
)
from data_pipelines.schemas.computer_language_schema import (
    ComputerLanguageSource,
    ComputerLanguageItem,
)


class BaseCollector(ABC):
    """모든 데이터 수집기의 기본 클래스."""

    def __init__(
        self,
        pipeline_type: str,  # "human" or "computer"
        raw_data_dir: str,
        processed_data_dir: str,
    ) -> None:
        self.pipeline_type = pipeline_type
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def collect(self, source_info: dict) -> list[dict]:
        """원천 데이터를 수집하여 딕셔너리 리스트로 반환한다."""
        raise NotImplementedError

    @abstractmethod
    def validate(self, item: dict) -> bool:
        """수집된 항목이 유효한지 검증한다."""
        raise NotImplementedError

    def save_raw(self, items: list[dict], source_id: str) -> str:
        """수집된 원천 데이터를 JSONL 형태로 저장한다."""
        filepath = self.raw_data_dir / f"{source_id}_{self.pipeline_type}_raw.jsonl"
        with open(filepath, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return str(filepath)

    def save_metadata(
        self,
        source: HumanLanguageSource | ComputerLanguageSource,
    ) -> str:
        """소스 메타데이터를 저장한다."""
        filepath = (
            self.raw_data_dir / f"{source.source_id}_metadata.json"
        )
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_id": source.source_id,
                    "collected_at": datetime.now().isoformat(),
                    "pipeline_type": self.pipeline_type,
                    **(
                        source.__dict__
                        if hasattr(source, "__dict__")
                        else {}
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        return str(filepath)

    def log_collection(
        self,
        source_id: str,
        total_collected: int,
        valid_count: int,
        notes: Optional[str] = None,
    ) -> None:
        """수집 로그를 기록한다."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "source_id": source_id,
            "pipeline_type": self.pipeline_type,
            "total_collected": total_collected,
            "valid_count": valid_count,
            "notes": notes or "",
        }
        log_path = self.processed_data_dir / "collection_log.jsonl"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


class HumanLanguageCollector(BaseCollector):
    """인간 언어 데이터 수집기."""

    def __init__(
        self,
        raw_data_dir: str,
        processed_data_dir: str,
    ) -> None:
        super().__init__("human", raw_data_dir, processed_data_dir)

    def collect(self, source_info: dict) -> list[dict]:
        """인간 언어 원천 데이터 수집."""
        raise NotImplementedError("구체적인 수집기에서 구현해야 합니다.")

    def validate(self, item: dict) -> bool:
        """인간 언어 항목 검증."""
        required_fields = ["item_id", "source_id", "language", "text"]
        return all(field in item and item[field] for field in required_fields)


class ComputerLanguageCollector(BaseCollector):
    """컴퓨터 언어 데이터 수집기."""

    def __init__(
        self,
        raw_data_dir: str,
        processed_data_dir: str,
    ) -> None:
        super().__init__("computer", raw_data_dir, processed_data_dir)

    def collect(self, source_info: dict) -> list[dict]:
        """컴퓨터 언어 원천 데이터 수집."""
        raise NotImplementedError("구체적인 수집기에서 구현해야 합니다.")

    def validate(self, item: dict) -> bool:
        """컴퓨터 언어 항목 검증."""
        required_fields = ["item_id", "source_id", "title", "abstract"]
        return all(field in item and item[field] for field in required_fields)


def create_collector(
    pipeline_type: str,
    raw_data_dir: str,
    processed_data_dir: str,
) -> BaseCollector:
    """파이프라인 타입에 따른 수집기 인스턴스를 생성한다."""
    if pipeline_type == "human":
        return HumanLanguageCollector(raw_data_dir, processed_data_dir)
    if pipeline_type == "computer":
        return ComputerLanguageCollector(raw_data_dir, processed_data_dir)
    raise ValueError(f"지원하지 않는 파이프라인 타입: {pipeline_type}")
