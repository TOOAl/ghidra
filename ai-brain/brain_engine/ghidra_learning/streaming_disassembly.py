"""Phase 5-2: Streaming Disassembly for Large Binaries.

외장 하드의 대용량 바이너리를 메모리 제약 내에서 청크 단위로
디스어셈블한다. x86/x64 가변 길이 명령어 경계를 보존하며,
청크 간 중첩 영역을 두고 명령어 분절을 방지한다.

Design principles:
  - 청크 단위 스트리밍: 전체 바이너리를 메모리에 올리지 않음
  - 명령어 경계 보존: 청크 끝에서 명령어가 잘리지 않도록 중첩 처리
  - 청크 전략 플러그인: 고정 크기, 섹션 인식 등 전략 교체 가능
  - 결과 누적: 청크별 결과를 병합하여 최종 디스어셈블 결과 생성
  - 순수 Python 표준 라이브러리 사용
"""

from __future__ import annotations

import mmap
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .x86_disassembler import (
    DisassemblyResult,
    Instruction,
    X86Disassembler,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE: int = 1024 * 1024   # 1 MB per chunk
DEFAULT_OVERLAP_SIZE: int = 16          # x86 max instruction length + margin
DEFAULT_MAX_CHUNKS: int = 10000
DEFAULT_MAX_INSTRUCTIONS_PER_CHUNK: int = 50000


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ChunkInfo:
    """청크 메타데이터."""

    chunk_id: int
    offset: int
    size: int
    file_offset: int  # 원본 파일 내 오프셋
    instruction_count: int = 0
    disassembly_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "offset": self.offset,
            "size": self.size,
            "file_offset": self.file_offset,
            "instruction_count": self.instruction_count,
            "disassembly_time_ms": self.disassembly_time_ms,
        }


@dataclass
class DisassemblyChunk:
    """단일 청크의 디스어셈블 결과."""

    chunk_info: ChunkInfo
    instructions: list[Instruction] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_info": self.chunk_info.to_dict(),
            "instruction_count": len(self.instructions),
            "instructions": [ins.to_dict() for ins in self.instructions],
        }


@dataclass
class StreamingResult:
    """스트리밍 디스어셈블 최종 결과."""

    chunks: list[DisassemblyChunk] = field(default_factory=list)
    total_instructions: int = 0
    total_chunks: int = 0
    total_bytes: int = 0
    total_time_ms: float = 0.0
    skipped_boundaries: int = 0  # 경계에서 건너뛴 바이트 수

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_instructions": self.total_instructions,
            "total_chunks": self.total_chunks,
            "total_bytes": self.total_bytes,
            "total_time_ms": self.total_time_ms,
            "skipped_boundaries": self.skipped_boundaries,
            "chunks": [c.to_dict() for c in self.chunks],
        }


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class ChunkStrategy(ABC):
    """청크 분할 전략 추상 기반 클래스.

    신규 청크 분할 방식(섹션 기반, 함수 기반 등)을 추가하려면
    이 클래스를 상속하여 구현한다.
    """

    @abstractmethod
    def plan_chunks(
        self,
        file_size: int,
        chunk_size: int,
        overlap_size: int,
        max_chunks: int,
    ) -> list[tuple[int, int]]:
        """파일 크기 기반으로 청크 (offset, size) 목록을 계획한다.

        Returns:
            [(start_offset, chunk_size), ...]
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Default chunk strategy
# ---------------------------------------------------------------------------


class FixedSizeChunkStrategy(ChunkStrategy):
    """고정 크기 청크 분할 전략.

    파일을 고정 크기 청크로 나누며, 인접 청크 간 overlap_size만큼
    중첩하여 명령어 분절을 방지한다.
    """

    def plan_chunks(
        self,
        file_size: int,
        chunk_size: int,
        overlap_size: int,
        max_chunks: int,
    ) -> list[tuple[int, int]]:
        chunks: list[tuple[int, int]] = []
        offset = 0
        chunk_id = 0

        while offset < file_size and chunk_id < max_chunks:
            remaining = file_size - offset
            size = min(chunk_size, remaining)
            chunks.append((offset, size))
            offset += size
            # 다음 청크 시작점을 오버랩만큼 뒤로 당겨 명령어 경계 보존
            if offset < file_size:
                offset = max(0, offset - overlap_size)
            chunk_id += 1

        return chunks


# ---------------------------------------------------------------------------
# Streaming disassembler
# ---------------------------------------------------------------------------


class StreamingDisassembler:
    """대용량 바이너리를 청크 단위로 디스어셈블한다.

    메모리 매핑(mmap) 또는 청크 단위 파일 읽기를 사용하여
    전체 파일을 메모리에 올리지 않고 처리한다.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap_size: int = DEFAULT_OVERLAP_SIZE,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_instructions_per_chunk: int = DEFAULT_MAX_INSTRUCTIONS_PER_CHUNK,
        chunk_strategy: ChunkStrategy | None = None,
        disassembler: X86Disassembler | None = None,
    ) -> None:
        self.chunk_size = max(16, chunk_size)
        self.overlap_size = max(0, overlap_size)
        self.max_chunks = max(1, max_chunks)
        self.max_instructions_per_chunk = max(1, max_instructions_per_chunk)
        self.chunk_strategy = chunk_strategy or FixedSizeChunkStrategy()
        self.disassembler = disassembler or X86Disassembler()

        self._chunks: list[DisassemblyChunk] = []
        self._callback: Callable[[ChunkInfo], None] | None = None

    def register_progress_callback(
        self, callback: Callable[[ChunkInfo], None]
    ) -> None:
        """청크 처리 완료 시 호출될 콜백을 등록한다."""
        self._callback = callback

    def disassemble_file(
        self,
        file_path: Path | str,
        base_address: int = 0x1000,
        max_instructions: int = 1000000,
    ) -> StreamingResult:
        """파일을 청크 단위로 디스어셈블한다.

        Args:
            file_path: 이진 파일 경로
            base_address: 코드 시작 가상 주소
            max_instructions: 전체 최대 명령어 수 (자원 보호)

        Returns:
            StreamingResult: 스트리밍 디스어셈블 결과
        """
        import time

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        file_size = path.stat().st_size
        start_time = time.time()

        # 청크 계획 수립
        chunk_plans = self.chunk_strategy.plan_chunks(
            file_size, self.chunk_size, self.overlap_size, self.max_chunks
        )

        result = StreamingResult()
        result.total_bytes = file_size
        result.total_chunks = len(chunk_plans)

        prev_boundary_addr: int | None = None  # 이전 청크의 마지막 명령어 주소
        total_consumed = 0

        with path.open("rb") as f:
            # 대용량 파일을 위해 mmap 사용 (선택적, fallback to read)
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                use_mmap = True
            except (OSError, ValueError):
                use_mmap = False

            try:
                for chunk_id, (offset, size) in enumerate(chunk_plans):
                    if total_consumed >= max_instructions:
                        break

                    # 청크 데이터 읽기
                    if use_mmap:
                        chunk_data = mm[offset : offset + size]
                    else:
                        f.seek(offset)
                        chunk_data = f.read(size)

                    if not chunk_data:
                        break

                    # 청크 시작 주소 계산 (오버랩 고려)
                    chunk_base = base_address + offset

                    # 디스어셈블
                    chunk_start_time = time.time()
                    chunk_result: DisassemblyResult = (
                        self.disassembler.disassemble(
                            chunk_data,
                            start_address=chunk_base,
                            max_instructions=self.max_instructions_per_chunk,
                        )
                    )
                    chunk_time_ms = (time.time() - chunk_start_time) * 1000.0

                    instructions = chunk_result.instructions

                    # 경계 보존: 이전 청크와 겹치는 명령어 제거
                    if prev_boundary_addr is not None:
                        filtered: list[Instruction] = []
                        for ins in instructions:
                            if ins.address >= prev_boundary_addr:
                                filtered.append(ins)
                        removed = len(instructions) - len(filtered)
                        instructions = filtered
                        result.skipped_boundaries += removed

                    if not instructions:
                        continue

                    # 마지막 명령어 주소 기록 (다음 청크 경계 보존용)
                    last_ins = instructions[-1]
                    prev_boundary_addr = last_ins.address + last_ins.length

                    chunk_info = ChunkInfo(
                        chunk_id=chunk_id,
                        offset=offset,
                        size=size,
                        file_offset=offset,
                        instruction_count=len(instructions),
                        disassembly_time_ms=chunk_time_ms,
                    )

                    chunk = DisassemblyChunk(
                        chunk_info=chunk_info,
                        instructions=instructions,
                    )
                    self._chunks.append(chunk)
                    result.chunks.append(chunk)
                    result.total_instructions += len(instructions)
                    total_consumed += len(instructions)

                    # 진행 콜백
                    if self._callback is not None:
                        try:
                            self._callback(chunk_info)
                        except Exception:
                            pass

            finally:
                if use_mmap:
                    mm.close()

        result.total_time_ms = (time.time() - start_time) * 1000.0
        return result

    def disassemble_bytes(
        self,
        data: bytes,
        base_address: int = 0x1000,
        max_instructions: int = 1000000,
    ) -> StreamingResult:
        """바이트 배열을 청크 단위로 디스어셈블한다 (메모리 내 데이터용)."""
        import time

        start_time = time.time()
        file_size = len(data)

        chunk_plans = self.chunk_strategy.plan_chunks(
            file_size, self.chunk_size, self.overlap_size, self.max_chunks
        )

        result = StreamingResult()
        result.total_bytes = file_size
        result.total_chunks = len(chunk_plans)

        prev_boundary_addr: int | None = None
        total_consumed = 0

        for chunk_id, (offset, size) in enumerate(chunk_plans):
            if total_consumed >= max_instructions:
                break

            chunk_data = data[offset : offset + size]
            if not chunk_data:
                break

            chunk_base = base_address + offset

            chunk_start_time = time.time()
            chunk_result: DisassemblyResult = self.disassembler.disassemble(
                chunk_data,
                start_address=chunk_base,
                max_instructions=self.max_instructions_per_chunk,
            )
            chunk_time_ms = (time.time() - chunk_start_time) * 1000.0

            instructions = chunk_result.instructions

            if prev_boundary_addr is not None:
                filtered = [
                    ins for ins in instructions
                    if ins.address >= prev_boundary_addr
                ]
                removed = len(instructions) - len(filtered)
                instructions = filtered
                result.skipped_boundaries += removed

            if not instructions:
                continue

            last_ins = instructions[-1]
            prev_boundary_addr = last_ins.address + last_ins.length

            chunk_info = ChunkInfo(
                chunk_id=chunk_id,
                offset=offset,
                size=size,
                file_offset=offset,
                instruction_count=len(instructions),
                disassembly_time_ms=chunk_time_ms,
            )

            chunk = DisassemblyChunk(
                chunk_info=chunk_info,
                instructions=instructions,
            )
            self._chunks.append(chunk)
            result.chunks.append(chunk)
            result.total_instructions += len(instructions)
            total_consumed += len(instructions)

            if self._callback is not None:
                try:
                    self._callback(chunk_info)
                except Exception:
                    pass

        result.total_time_ms = (time.time() - start_time) * 1000.0
        return result

    def get_all_instructions(self) -> list[Instruction]:
        """모든 청크의 명령어를 순서대로 반환한다."""
        all_ins: list[Instruction] = []
        for chunk in self._chunks:
            all_ins.extend(chunk.instructions)
        return all_ins

    def get_stats(self) -> dict[str, Any]:
        """스트리밍 디스어셈블러 통계를 반환한다."""
        total_time = sum(
            c.chunk_info.disassembly_time_ms for c in self._chunks
        )
        total_ins = sum(c.chunk_info.instruction_count for c in self._chunks)
        return {
            "total_chunks": len(self._chunks),
            "total_instructions": total_ins,
            "total_time_ms": total_time,
            "avg_time_per_chunk_ms": total_time / len(self._chunks)
            if self._chunks
            else 0.0,
            "chunk_size": self.chunk_size,
            "overlap_size": self.overlap_size,
        }

    def clear(self) -> None:
        """누적된 청크 결과를 초기화한다."""
        self._chunks.clear()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_streaming_disassembler(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap_size: int = DEFAULT_OVERLAP_SIZE,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
) -> StreamingDisassembler:
    """스트리밍 디스어셈블러를 생성한다."""
    return StreamingDisassembler(
        chunk_size=chunk_size,
        overlap_size=overlap_size,
        max_chunks=max_chunks,
    )


def stream_disassemble_file(
    file_path: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    base_address: int = 0x1000,
    max_instructions: int = 1000000,
) -> StreamingResult:
    """파일을 스트리밍 디스어셈블한다 (편의 함수)."""
    dec = create_streaming_disassembler(chunk_size=chunk_size)
    return dec.disassemble_file(
        file_path, base_address=base_address, max_instructions=max_instructions
    )


__all__ = [
    "ChunkInfo",
    "DisassemblyChunk",
    "StreamingResult",
    "ChunkStrategy",
    "FixedSizeChunkStrategy",
    "StreamingDisassembler",
    "create_streaming_disassembler",
    "stream_disassemble_file",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OVERLAP_SIZE",
    "DEFAULT_MAX_CHUNKS",
    "DEFAULT_MAX_INSTRUCTIONS_PER_CHUNK",
]
