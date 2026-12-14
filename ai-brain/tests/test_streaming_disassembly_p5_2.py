"""Phase 5-2: Streaming Disassembly tests."""

from pathlib import Path

from brain_engine.ghidra_learning.streaming_disassembly import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_CHUNKS,
    DEFAULT_OVERLAP_SIZE,
    ChunkInfo,
    DisassemblyChunk,
    FixedSizeChunkStrategy,
    StreamingDisassembler,
    StreamingResult,
    create_streaming_disassembler,
    stream_disassemble_file,
)


def test_chunk_info_to_dict() -> None:
    """ChunkInfo가 딕셔너리로 변환된다."""
    info = ChunkInfo(
        chunk_id=0, offset=0, size=1024, file_offset=0,
        instruction_count=10, disassembly_time_ms=5.5,
    )
    d = info.to_dict()
    assert d["chunk_id"] == 0
    assert d["size"] == 1024
    assert d["instruction_count"] == 10


def test_disassembly_chunk_to_dict() -> None:
    """DisassemblyChunk가 딕셔너리로 변환된다."""
    chunk = DisassemblyChunk(
        chunk_info=ChunkInfo(chunk_id=0, offset=0, size=100, file_offset=0),
        instructions=[],
    )
    d = chunk.to_dict()
    assert d["instruction_count"] == 0
    assert d["chunk_info"]["chunk_id"] == 0


def test_streaming_result_to_dict() -> None:
    """StreamingResult가 딕셔너리로 변환된다."""
    result = StreamingResult(
        total_instructions=100,
        total_chunks=5,
        total_bytes=5000,
        total_time_ms=50.0,
        skipped_boundaries=2,
    )
    d = result.to_dict()
    assert d["total_instructions"] == 100
    assert d["total_chunks"] == 5
    assert d["skipped_boundaries"] == 2


def test_fixed_size_chunk_strategy() -> None:
    """고정 크기 청크 전략이 올바른 오프셋을 생성한다."""
    strategy = FixedSizeChunkStrategy()
    chunks = strategy.plan_chunks(
        file_size=5000, chunk_size=1000, overlap_size=10, max_chunks=100
    )
    assert len(chunks) > 0
    assert chunks[0][0] == 0  # 첫 번째 청크는 0에서 시작


def test_streaming_disassembler_creation() -> None:
    """StreamingDisassembler가 생성된다."""
    dec = create_streaming_disassembler()
    assert dec is not None
    assert dec.chunk_size == DEFAULT_CHUNK_SIZE
    assert dec.overlap_size == DEFAULT_OVERLAP_SIZE


def test_streaming_disassemble_bytes_simple() -> None:
    """간단한 바이트 배열을 스트리밍 디스어셈블한다."""
    # NOP (0x90) x 100, RET (0xc3)
    data = b"\x90" * 100 + b"\xc3"
    dec = StreamingDisassembler(chunk_size=50, overlap_size=16)
    result = dec.disassemble_bytes(data)
    assert result.total_instructions > 0
    assert result.total_bytes == len(data)
    assert result.total_time_ms >= 0


def test_streaming_disassemble_bytes_chunked() -> None:
    """청크 크기보다 큰 데이터를 분할 처리한다."""
    data = b"\x90" * 2000  # 2000 NOPs
    dec = StreamingDisassembler(chunk_size=500, overlap_size=16)
    result = dec.disassemble_bytes(data)
    assert result.total_chunks > 1
    assert result.total_instructions >= 2000


def test_streaming_disassemble_boundary_preservation() -> None:
    """청크 경계에서 명령어 분절이 방지된다."""
    # 명령어 경계를 보존하기 위해 오버랩 사용
    data = b"\x90" * 500
    dec = StreamingDisassembler(chunk_size=100, overlap_size=16)
    dec.disassemble_bytes(data)
    # 중복되지 않은 고유 명령어 수
    all_ins = dec.get_all_instructions()
    addresses = [ins.address for ins in all_ins]
    assert len(addresses) == len(set(addresses))  # 중복 주소 없음


def test_streaming_disassemble_empty() -> None:
    """빈 데이터에 대한 디스어셈블이 동작한다."""
    dec = StreamingDisassembler()
    result = dec.disassemble_bytes(b"")
    assert result.total_instructions == 0
    assert result.total_chunks == 0


def test_streaming_disassemble_stats() -> None:
    """통계 조회가 동작한다."""
    data = b"\x90" * 100 + b"\xc3"
    dec = StreamingDisassembler()
    dec.disassemble_bytes(data)
    stats = dec.get_stats()
    assert "total_chunks" in stats
    assert "total_instructions" in stats
    assert "chunk_size" in stats
    assert "overlap_size" in stats


def test_streaming_disassemble_clear() -> None:
    """clear가 누적된 결과를 초기화한다."""
    data = b"\x90" * 100
    dec = StreamingDisassembler()
    dec.disassemble_bytes(data)
    assert len(dec._chunks) > 0
    dec.clear()
    assert len(dec._chunks) == 0


def test_streaming_disassemble_register_callback() -> None:
    """진행 콜백이 등록되고 호출된다."""
    dec = StreamingDisassembler(chunk_size=100, overlap_size=16)
    callbacks = []
    dec.register_progress_callback(lambda info: callbacks.append(info.chunk_id))

    data = b"\x90" * 500
    dec.disassemble_bytes(data)
    assert len(callbacks) > 0


def test_create_streaming_disassembler_custom() -> None:
    """커스텀 설정으로 생성한다."""
    dec = create_streaming_disassembler(
        chunk_size=4096, overlap_size=8, max_chunks=100
    )
    assert dec.chunk_size == 4096
    assert dec.overlap_size == 8


def test_stream_disassemble_file_with_pe(tmp_path: Path) -> None:
    """PE 파일을 스트리밍 디스어셈블한다."""
    # MZ 헤더 + PE 시그니처가 있는 최소 PE 파일 픽스처
    pe_bytes = bytearray(0x1000)
    pe_bytes[0:2] = b"MZ"
    pe_bytes[0x3C:0x40] = b"\x80\x00\x00\x00"  # e_lfanew = 0x80
    pe_bytes[0x80:0x84] = b"PE\x00\x00"
    pe_bytes[0x84:0x86] = b"\x4c\x01"  # Machine = I386
    pe_bytes[0x86:0x88] = b"\x01\x00"  # NumberOfSections = 1
    pe_bytes[0x88:0x8C] = b"\x00\x00\x00\x00"
    pe_bytes[0x8C:0x90] = b"\x00\x00\x00\x00"
    pe_bytes[0x90:0x94] = b"\x00\x00\x00\x00"
    pe_bytes[0x94:0x96] = b"\x20\x00"  # SizeOfOptionalHeader
    pe_bytes[0x96:0x98] = b"\x01\x02"
    pe_bytes[0x98:0x9A] = b"\x0b\x01"  # Magic = PE32
    pe_bytes[0x9A:0x9B] = b"\x00"
    pe_bytes[0x9B:0x9C] = b"\x00"
    pe_bytes[0x9C:0xA0] = b"\x00\x00\x00\x00"
    pe_bytes[0xA0:0xA4] = b"\x00\x00\x00\x00"
    pe_bytes[0xA4:0xA8] = b"\x00\x00\x00\x00"
    pe_bytes[0xA8:0xAC] = b"\x00\x00\x00\x00"
    pe_bytes[0xAC:0xB0] = b"\x00\x00\x00\x00"
    pe_bytes[0xB0:0xB4] = b"\x00\x10\x00\x00"  # ImageBase = 0x1000
    pe_bytes[0xB8:0xBA] = b"\x00\x10"
    pe_bytes[0xBA:0xBC] = b"\x00\x00"
    pe_bytes[0xE8:0xEC] = b"\x02\x00"
    pe_bytes[0xF0:0xF8] = b".text\x00\x00\x00"
    pe_bytes[0xFC:0x100] = b"\x00\x10\x00\x00"  # VirtualAddress = 0x1000
    section_data = b"\x90" * 50 + b"\xc3"
    pe_bytes[0x200:0x200 + len(section_data)] = section_data
    pe_bytes[0x100:0x104] = len(section_data).to_bytes(4, "little")
    pe_bytes[0x104:0x108] = (0x200).to_bytes(4, "little")

    p = tmp_path / "test.exe"
    p.write_bytes(bytes(pe_bytes))
    result = stream_disassemble_file(p, chunk_size=256)
    assert isinstance(result, StreamingResult)
    assert result.total_bytes > 0


def test_streaming_disassemble_max_instructions_limit() -> None:
    """최대 명령어 수 제한이 청크 단위로 적용된다."""
    data = b"\x90" * 10000
    dec = StreamingDisassembler(chunk_size=100, overlap_size=16)
    result = dec.disassemble_bytes(data, max_instructions=500)
    # max_instructions는 청크 경계를 넘지 않는 선에서 적용되므로
    # 500 이하이거나, 첫 청크가 100바이트이므로 100 정도 예상
    assert result.total_instructions <= 500 + 100  # 여유분


def test_streaming_disassemble_instruction_ordering() -> None:
    """명령어가 주소 순서대로 정렬된다."""
    data = b"\x90" * 200 + b"\xc3"
    dec = StreamingDisassembler(chunk_size=100, overlap_size=16)
    dec.disassemble_bytes(data)
    all_ins = dec.get_all_instructions()
    addresses = [ins.address for ins in all_ins]
    assert addresses == sorted(addresses)


def test_constants() -> None:
    """상수들이 정의된다."""
    assert DEFAULT_CHUNK_SIZE > 0
    assert DEFAULT_OVERLAP_SIZE > 0
    assert DEFAULT_MAX_CHUNKS > 0
