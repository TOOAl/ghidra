#!/usr/bin/env python3
"""
Phase 13: Machine ID.

외장 하드 동기화에 참여하는 각 머신을 고유하게 식별하는 ID를 생성·관리한다.
오프라인 환경에서 작동하며, 머신 고유 특성(호스트명, MAC 주소 일부, 랜덤 시드)을
조합해 충돌 가능성을 최소화한다.

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MACHINE_ID_FILENAME: str = ".brain_machine_id"
DEFAULT_ID_LENGTH: int = 16


# ---------------------------------------------------------------------------
# Machine ID generator
# ---------------------------------------------------------------------------


class MachineIdGenerator:
    """머신 고유 ID를 생성하고 지속 저장한다."""

    def __init__(
        self,
        state_dir: Path | str,
        id_filename: str = DEFAULT_MACHINE_ID_FILENAME,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.id_path = self.state_dir / id_filename
        self._cached_id: str | None = None

    def _generate_host_fingerprint(self) -> str:
        """호스트 고유 특성을 수집해 지문 문자열을 만든다."""
        parts: list[str] = []
        try:
            parts.append(platform.node() or "unknown-host")
        except Exception:
            parts.append("unknown-host")
        try:
            parts.append(platform.system() or "unknown-os")
        except Exception:
            parts.append("unknown-os")
        try:
            parts.append(platform.machine() or "unknown-arch")
        except Exception:
            parts.append("unknown-arch")
        try:
            parts.append(str(os.getpid()))
        except Exception:
            parts.append("0")
        parts.append(str(time.time_ns()))
        parts.append(str(uuid.uuid4().hex[:12]))
        return "|".join(parts)

    def _derive_id(self, fingerprint: str) -> str:
        """지문에서 고정 길이 ID를 파생한다."""
        digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
        return digest[:DEFAULT_ID_LENGTH]

    def generate_or_load(self) -> str:
        """저장된 머신 ID가 있으면 로드, 없으면 새로 생성해 저장한다."""
        if self._cached_id is not None:
            return self._cached_id

        # 기존 ID 로드 시도
        if self.id_path.exists():
            try:
                saved = self.id_path.read_text(encoding="utf-8").strip()
                if saved:
                    data = json.loads(saved)
                    mid = data.get("machine_id", "")
                    if mid:
                        self._cached_id = mid
                        return self._cached_id
            except Exception:
                pass  # 손상된 파일이면 새로 생성

        # 새로 생성
        fingerprint = self._generate_host_fingerprint()
        machine_id = self._derive_id(fingerprint)

        # 지속 저장
        try:
            record = {
                "machine_id": machine_id,
                "created_at": time.time(),
                "fingerprint_hash": hashlib.sha256(
                    fingerprint.encode("utf-8")
                ).hexdigest()[:16],
            }
            tmp = self.id_path.with_suffix(self.id_path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.id_path)
        except Exception:
            pass  # 저장 실패해도 메모리 상 ID는 사용 가능

        self._cached_id = machine_id
        return machine_id

    def get_id(self) -> str:
        """현재 머신 ID를 반환한다 (없으면 생성)."""
        if self._cached_id is None:
            return self.generate_or_load()
        return self._cached_id


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def get_or_create_machine_id(
    state_dir: Path | str,
    id_filename: str = DEFAULT_MACHINE_ID_FILENAME,
) -> str:
    """머신 ID를 반환하거나 새로 생성해 반환한다."""
    generator = MachineIdGenerator(
        state_dir=state_dir, id_filename=id_filename
    )
    return generator.generate_or_load()
