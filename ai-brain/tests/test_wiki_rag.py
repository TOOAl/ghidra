#!/usr/bin/env python3
"""
Wiki RAG 모듈 테스트
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from brain_engine.wiki_rag import (
    DEFAULT_CONTEXT_CHARS,
    DEFAULT_TOP_K,
    WikiRAG,
    create_wiki_rag,
    parse_wiki_note,
)
from scripts.run_wiki_rag import (
    cmd_search,
    cmd_stats,
    main,
)

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_vault(tmp_path: Path) -> Path:
    """테스트용 vault 디렉토리를 생성한다."""
    vault_dir = tmp_path / "vault"
    wiki_dir = vault_dir / "10_Wiki"
    wiki_dir.mkdir(parents=True)

    # 테스트용 위키 노트들
    notes = [
        {
            "title": "초소형 언어모델(SLM)과 4비트 양자화 원리",
            "category": "AI모델·양자화",
            "tags": ["SLM", "양자화", "4비트"],
            "summary": "수천억 개의 거대 모델 대신 0.5B~4B 초소형 모델을 4비트로 압축한다.",
            "content": "# 초소형 언어모델(SLM)과 4비트 양자화 원리\n\n수천억 개의 거대 모델 대신 0.5B~4B 초소형 모델의 숫자 눈금을 16비트에서 4비트·8비트로 압축하면 데이터센터 GPU 없이 일반 노트북 RAM에서 빠르게 돌아간다.\n\n원본 FP16 대비 4비트(Q4_K_M) 양자화는 용량을 약 70~75% 줄이면서 핵심 추론 능력을 대부분 유지한다.\n",
            "links": ["외장하드 서식형 포터블 다마고치 두뇌 설계"],
        },
        {
            "title": "외장하드 서식형 포터블 다마고치 두뇌 설계",
            "category": "포터블·인프라",
            "tags": ["외장하드", "포터블AI", "다마고치"],
            "summary": "모델 가중치와 마크다운 기억 금고를 모두 외장하드 한 폴더 안에 가둔다.",
            "content": "# 외장하드 서식형 포터블 다마고치 두뇌 설계\n\n모델 가중치(GGUF), 추론 실행기, 마크다운 기억 금고(vault), 다마고치 영혼(soul.json)을 모두 외장하드 한 폴더 안에 상대경로로 가두어 어느 PC에 꽂아도 즉시 깨어난다.\n",
            "links": ["초소형 언어모델(SLM)과 4비트 양자화 원리"],
        },
        {
            "title": "Ghidra 헤드리스와 로컬 AI 역공학 결합",
            "category": "역공학·보안",
            "tags": ["Ghidra", "역공학", "보안분석"],
            "summary": "Ghidra analyzeHeadless가 실행 파일에서 함수를 추출하면 포터블 AI 두뇌가 이를 해석한다.",
            "content": "# Ghidra 헤드리스와 로컬 AI 역공학 결합\n\nTOOAl/ghidra에서 빌드한 Ghidra 12.3의 analyzeHeadless가 실행 파일에서 함수·문자열·호출 구조를 추출하면, 포터블 AI 두뇌가 이를 해석해 위키 지식으로 축적한다.\n",
            "links": [],
        },
    ]

    for note in notes:
        content = f"---\ntitle: {note['title']}\ncategory: {note['category']}\ntags: [{', '.join(note['tags'])}]\n---\n\n{note['content']}"
        (wiki_dir / f"{note['title']}.md").write_text(content, encoding="utf-8")

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)

    return vault_dir


@pytest.fixture
def wiki_rag(tmp_vault: Path) -> WikiRAG:
    """테스트용 WikiRAG 인스턴스를 생성한다."""
    state_dir = tmp_vault / "state"
    return WikiRAG(vault_dir=tmp_vault, state_dir=state_dir)


# ---------------------------------------------------------------------------
# 파싱 테스트
# ---------------------------------------------------------------------------


def test_parse_wiki_note(tmp_path: Path) -> None:
    """위키 노트 파싱."""
    md_content = """---
title: 테스트 노트
category: 테스트
tags: [키워드1, 키워드2]
---

# 테스트 노트

이것은 테스트 내용입니다.

[[관련 문서 1]]
[[관련 문서 2]]
"""
    md_path = tmp_path / "테스트_노트.md"
    md_path.write_text(md_content, encoding="utf-8")

    note = parse_wiki_note(md_path)
    assert note is not None
    assert note["title"] == "테스트 노트"
    assert note["category"] == "테스트"
    assert "키워드1" in note["tags"]
    assert "키워드2" in note["tags"]
    assert "테스트 내용" in note["content"]
    assert "관련 문서 1" in note["links"]
    assert "관련 문서 2" in note["links"]


def test_parse_wiki_note_no_frontmatter(tmp_path: Path) -> None:
    """frontmatter 없는 위키 노트 파싱."""
    md_content = "# 그냥 노트\n\n내용만 있는 노트입니다.\n"
    md_path = tmp_path / "그냥_노트.md"
    md_path.write_text(md_content, encoding="utf-8")

    note = parse_wiki_note(md_path)
    assert note is not None
    assert note["title"] == "그냥_노트"
    assert note["category"] != ""  # infer_category로 기본값 설정


# ---------------------------------------------------------------------------
# WikiRAG 엔진 테스트
# ---------------------------------------------------------------------------


def test_wiki_rag_init(wiki_rag: WikiRAG) -> None:
    """WikiRAG 초기화."""
    assert wiki_rag is not None
    assert len(wiki_rag.notes) == 3
    assert wiki_rag.semantic is not None


def test_wiki_rag_stats(wiki_rag: WikiRAG) -> None:
    """지식베이스 통계."""
    stats = wiki_rag.get_stats()
    assert stats["total_notes"] == 3
    assert stats["total_words"] > 0
    assert "AI모델·양자화" in stats["categories"]
    assert "포터블·인프라" in stats["categories"]


def test_wiki_rag_retrieve(wiki_rag: WikiRAG) -> None:
    """의미 기반 검색."""
    results = wiki_rag.retrieve("양자화 모델 크기 줄이는 방법", top_k=3)
    assert len(results) > 0
    # 양자화 관련 노트가 상위에 있어야 함
    assert any("양자화" in r["title"] for r in results[:2])


def test_wiki_rag_retrieve_empty_query(wiki_rag: WikiRAG) -> None:
    """빈 질문 검색."""
    results = wiki_rag.retrieve("", top_k=3)
    assert isinstance(results, list)


def test_wiki_rag_retrieve_by_keyword(wiki_rag: WikiRAG) -> None:
    """키워드 검색."""
    results = wiki_rag.retrieve_by_keyword("Ghidra", top_k=3)
    assert len(results) == 1
    assert "Ghidra" in results[0]["title"]


def test_wiki_rag_format_context(wiki_rag: WikiRAG) -> None:
    """컨텍스트 포맷팅."""
    results = wiki_rag.retrieve("양자화", top_k=2)
    context = wiki_rag.format_context(results)
    assert "관련 위키 지식" in context
    assert "[/관련 위키 지식]" in context


def test_wiki_rag_build_prompt(wiki_rag: WikiRAG) -> None:
    """프롬프트 구성."""
    prompt = wiki_rag.build_prompt("양자화란 무엇인가?")
    assert "질문: 양자화란 무엇인가?" in prompt
    assert "답변:" in prompt
    assert "양자화 AI 두뇌" in prompt  # 시스템 지시문


def test_wiki_rag_create_wiki_rag(tmp_vault: Path) -> None:
    """편의 함수 create_wiki_rag."""
    state_dir = tmp_vault / "state"
    rag = create_wiki_rag(vault_dir=tmp_vault, state_dir=state_dir)
    assert isinstance(rag, WikiRAG)
    assert len(rag.notes) == 3


# ---------------------------------------------------------------------------
# 상수 테스트
# ---------------------------------------------------------------------------


def test_defaults() -> None:
    """기본값 상수."""
    assert DEFAULT_TOP_K == 5
    assert DEFAULT_CONTEXT_CHARS == 1500


# ---------------------------------------------------------------------------
# CLI 통합 테스트
# ---------------------------------------------------------------------------


def test_cli_stats(tmp_vault: Path) -> None:
    """CLI stats 명령."""
    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--stats",
        ]
    )
    assert exit_code == 0


def test_cli_stats_json(tmp_vault: Path) -> None:
    """CLI stats JSON 출력."""
    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--stats",
            "--json",
        ]
    )
    assert exit_code == 0


def test_cli_search(tmp_vault: Path) -> None:
    """CLI 검색 명령."""
    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--query",
            "양자화 모델",
            "--top-k",
            "2",
        ]
    )
    assert exit_code == 0


def test_cli_search_json(tmp_vault: Path) -> None:
    """CLI 검색 JSON 출력."""
    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--query",
            "양자화 모델",
            "--json",
        ]
    )
    assert exit_code == 0


def test_cli_infer_with_wiki(
    tmp_vault: Path,
    tmp_path: Path,
) -> None:
    """CLI 위키 연동 추론."""
    # 테스트용 .sbrain 파일 생성

    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test_model",
        "model_type": "test",
        "tensor_infos": [
            {
                "name": "layer1.weight",
                "shape": [2, 4],
                "dtype": "torch.float32",
                "numel": 8,
                "offset": 0,
                "length": 20,
            }
        ],
    }
    scale = struct.pack("<f", 1.0)
    nibbles = bytes([0xC4, 0xF1, 0x88, 0x88] * 4)
    weight_bytes = scale + nibbles

    from scripts.sbrain_tool import write_sbrain

    sbrain_path = tmp_path / "test.sbrain"
    write_sbrain(sbrain_path, metadata, weight_bytes)

    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--model",
            str(sbrain_path),
            "--input",
            "양자화 모델이란 무엇인가?",
            "--task",
            "sentiment",
            "--lang",
            "ko",
            "--with-wiki",
            "--top-k",
            "2",
        ]
    )
    assert exit_code == 0


def test_cli_infer_with_wiki_json(tmp_vault: Path, tmp_path: Path) -> None:
    """CLI 위키 연동 추론 JSON 출력."""

    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test_model",
        "model_type": "test",
        "tensor_infos": [],
    }
    scale = struct.pack("<f", 1.0)
    nibbles = bytes([0x88] * 16)
    weight_bytes = scale + nibbles

    from scripts.sbrain_tool import write_sbrain

    sbrain_path = tmp_path / "test.sbrain"
    write_sbrain(sbrain_path, metadata, weight_bytes)

    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--model",
            str(sbrain_path),
            "--input",
            "테스트",
            "--task",
            "sentiment",
            "--lang",
            "ko",
            "--with-wiki",
            "--json",
        ]
    )
    assert exit_code == 0


def test_cli_missing_model_for_wiki(tmp_vault: Path) -> None:
    """--with-wiki 사용 시 --model 누락."""
    state_dir = tmp_vault / "state"
    exit_code = main(
        [
            "--vault",
            str(tmp_vault),
            "--state",
            str(state_dir),
            "--input",
            "테스트",
            "--with-wiki",
        ]
    )
    assert exit_code == 1


def test_cli_no_args() -> None:
    """인수 없음 (도움말 출력)."""
    exit_code = main([])
    assert exit_code == 0


# ---------------------------------------------------------------------------
# cmd_* 함수 직접 호출 테스트
# ---------------------------------------------------------------------------


def test_cmd_stats(wiki_rag: WikiRAG) -> None:
    """cmd_stats 함수 직접 호출."""
    exit_code = cmd_stats(wiki_rag, json_output=False)
    assert exit_code == 0


def test_cmd_stats_json(wiki_rag: WikiRAG) -> None:
    """cmd_stats JSON 출력."""
    exit_code = cmd_stats(wiki_rag, json_output=True)
    assert exit_code == 0


def test_cmd_search(wiki_rag: WikiRAG) -> None:
    """cmd_search 함수 직접 호출."""
    exit_code = cmd_search(
        wiki_rag, "양자화 모델", top_k=2, max_chars=500, json_output=False
    )
    assert exit_code == 0


def test_cmd_search_json(wiki_rag: WikiRAG) -> None:
    """cmd_search JSON 출력."""
    exit_code = cmd_search(
        wiki_rag, "양자화 모델", top_k=2, max_chars=500, json_output=True
    )
    assert exit_code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
