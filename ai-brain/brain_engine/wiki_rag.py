#!/usr/bin/env python3
"""
Wiki RAG (Retrieval-Augmented Knowledge) — 로컬 위키 지식베이스 연동

외장하드 안에서 자라나는 양자화 AI 두뇌(.sbrain)에,
vault/10_Wiki/의 마크다운 위키 지식을 의미 기반으로 연동한다.

서버 불필요, 외부 API 호출 없음, 순수 Python + torch 없이 CPU-only로 동작한다.

핵심 설계:
  1. vault/10_Wiki/ 마크다운 파일을 읽어 제목·내용·태그를 파싱
  2. semantic_memory.py의 PPMI 의미 벡터로 질문과 위키 노트 간 유사도 계산
  3. 상위 K개 관련 노트를 컨텍스트로 구성하여 .sbrain 추론에 주입
  4. state/wiki_index.db + state/semantic.json 인덱스를 외장하드에 함께 보관

사용 예:
    from brain_engine.wiki_rag import WikiRAG

    rag = WikiRAG(vault_dir=Path("ai-brain/vault"), state_dir=Path("ai-brain/state"))
    ctx = rag.retrieve("양자화 모델 크기 줄이는 방법", top_k=3)
    print(rag.format_context(ctx))

    # CLI
    python scripts/run_wiki_rag.py --vault ai-brain/vault --state ai-brain/state \
        --query "양자화 모델" --top-k 3
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# 상위 디렉토리를 sys.path에 추가하여 brain_engine, scripts 임포트 가능하게 함
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.semantic_memory import (  # noqa: E402
    SemanticMemory,
    cosine,
)
from brain_engine.wiki_gardener import extract_keywords, infer_category  # noqa: E402

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

VAULT_WIKI_DIR_NAME: str = "10_Wiki"
INDEX_DB_NAME: str = "wiki_index.db"
SEMANTIC_JSON_NAME: str = "semantic.json"

DEFAULT_TOP_K: int = 5
DEFAULT_CONTEXT_CHARS: int = 1500  # 컨텍스트당 최대 문자 수 (토큰 절약)


# ---------------------------------------------------------------------------
# 위키 노트 파싱
# ---------------------------------------------------------------------------


def parse_wiki_note(path: Path) -> dict[str, Any] | None:
    """마크다운 위키 노트를 파싱하여 딕셔너리로 반환한다.

    YAML frontmatter(---로 감싼 블록)와 본문을 분리하고,
    [[Wiki Link]] 추출, 태그 파싱을 수행한다.

    Args:
        path: 마크다운 파일 경로

    Returns:
        {
            "path": str,
            "title": str,
            "category": str,
            "tags": list[str],
            "summary": str,
            "content": str,
            "links": list[str],
            "word_count": int,
        } 또는 파싱 실패 시 None
    """
    try:
        text: str = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    # YAML frontmatter 파싱
    metadata: dict[str, Any] = {}
    content: str = text

    if text.startswith("---\n"):
        end_marker = text.find("\n---\n", 4)
        if end_marker > 0:
            front = text[4:end_marker]
            content = text[end_marker + 5:]
            for line in front.splitlines():
                if ":" in line:
                    key, _, val = line.partition(":")
                    key = key.strip()
                    val = val.strip()
                    if val.startswith("[") and val.endswith("]"):
                        # 태그 리스트 파싱
                        inner = val[1:-1].strip()
                        if inner:
                            metadata[key] = [t.strip().strip('"') for t in inner.split(",")]
                        else:
                            metadata[key] = []
                    elif val.startswith('"') and val.endswith('"'):
                        metadata[key] = val[1:-1]
                    else:
                        metadata[key] = val

    title: str = metadata.get("title", path.stem)
    tags: list[str] = metadata.get("tags", [])
    category: str = metadata.get("category", infer_category(content))

    # 본문에서 [[Wiki Link]] 추출
    links: list[str] = re.findall(r"\[\[([^\]]+)\]\]", content)

    # 요약: 첫 번째 문단 또는 앞 200자
    summary: str = ""
    for para in content.split("\n\n"):
        para = para.strip()
        if para and not para.startswith("#"):
            summary = para[:200]
            break
    if not summary:
        summary = content[:200]

    # 링크 정리 (한글/영문만, 중복 제거)
    clean_links: list[str] = []
    seen: set[str] = set()
    for link in links:
        link = link.strip()
        if link and link not in seen:
            seen.add(link)
            clean_links.append(link)

    word_count: int = len(re.findall(r"[A-Za-z][A-Za-z0-9_.-]{1,24}|[가-힣]{2,12}|[0-9]+", content))

    return {
        "path": str(path),
        "title": title,
        "category": category,
        "tags": tags,
        "summary": summary,
        "content": content,
        "links": clean_links,
        "word_count": word_count,
    }


# ---------------------------------------------------------------------------
# Wiki RAG 엔진
# ---------------------------------------------------------------------------


class WikiRAG:
    """로컬 위키 지식베이스 연동 엔진.

    vault/10_Wiki/의 마크다운 노트를 읽고, 의미 기반으로 관련 노트를
    검색하여 .sbrain 추론에 주입할 컨텍스트를 구성한다.
    """

    def __init__(
        self,
        vault_dir: Path | str,
        state_dir: Path | str,
    ) -> None:
        """WikiRAG 엔진을 초기화한다.

        Args:
            vault_dir: vault 루트 디렉토리 (예: ai-brain/vault)
            state_dir: 상태 파일 디렉토리 (예: ai-brain/state)
        """
        self.vault_dir: Path = Path(vault_dir)
        self.state_dir: Path = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.wiki_dir: Path = self.vault_dir / VAULT_WIKI_DIR_NAME
        self.index_db: Path = self.state_dir / INDEX_DB_NAME
        self.semantic_json: Path = self.state_dir / SEMANTIC_JSON_NAME

        self.notes: list[dict[str, Any]] = []
        self.semantic: SemanticMemory | None = None

        # 위키 노트 로드
        self._load_notes()

        # 의미 기억 인덱스 로드 또는 구축
        self._init_semantic()

    # ------------------------------------------------------------------
    # 내부: 노트 로드 및 의미 인덱스
    # ------------------------------------------------------------------

    def _load_notes(self) -> None:
        """vault/10_Wiki/의 모든 마크다운 노트를 로드한다."""
        self.notes = []
        if not self.wiki_dir.exists():
            return

        for md_file in sorted(self.wiki_dir.glob("*.md")):
            note = parse_wiki_note(md_file)
            if note is not None:
                self.notes.append(note)

    def _init_semantic(self) -> None:
        """의미 기억 인덱스를 초기화한다.

        state/semantic.json이 있으면 로드하고, 없으면 구축한다.
        """
        self.semantic = SemanticMemory(state_dir=self.state_dir)

        # SemanticMemory는 __init__에서 _load()를 호출하므로,
        # 이미 학습된 상태면 vectors가 채워져 있음
        if not self.semantic.stats.get("trained", False) or not self.semantic.vectors:
            self._build_semantic()

    def _build_semantic(self) -> None:
        """위키 노트로부터 의미 인덱스를 구축한다."""
        if self.semantic is None or not self.notes:
            return

        documents: list[dict[str, Any]] = []
        for note in self.notes:
            documents.append(
                {
                    "slug": note["title"],
                    "title": note["title"],
                    "body": note["content"],
                    "category": note["category"],
                    "tags": note["tags"],
                }
            )

        if documents:
            self.semantic.ensure_trained(documents)
            self.semantic._save()

    # ------------------------------------------------------------------
    # 공개 API: 검색
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = 0.1,
    ) -> list[dict[str, Any]]:
        """질문과 의미적으로 유사한 위키 노트를 상위 K개 반환한다.

        Args:
            query: 검색할 질문 텍스트
            top_k: 반환할 최대 노트 수
            min_similarity: 최소 유사도 임계값

        Returns:
            관련 노트 리스트 (유사도 내림차순 정렬), 각 항목에
            similarity_score, matched_keywords 필드 추가
        """
        if self.semantic is None or not self.notes:
            return []

        # 의미 유사도 검색 (직접 구현: SemanticMemory에 search 메서드 없음)
        try:
            q_vec = self.semantic.query_vector(query)
            scored_notes: list[tuple[dict[str, Any], float]] = []
            for note in self.notes:
                # note_text()는 body 키를 읽으므로, 위키 노트의 content를 body로 매핑
                note_for_vec: dict[str, Any] = {
                    "title": note.get("title", ""),
                    "tags": note.get("tags", []),
                    "summary": note.get("summary", ""),
                    "body": note.get("content", ""),
                }
                n_vec = self.semantic.note_vector(note_for_vec)
                sim = cosine(q_vec, n_vec)
                scored_notes.append((note, sim))
            # 유사도 내림차순 정렬
            scored_notes.sort(key=lambda x: x[1], reverse=True)
            top_results = scored_notes[: top_k * 2]
        except Exception:
            top_results = []

        # 노트 매핑 및 키워드 보너스 적용
        matched: list[dict[str, Any]] = []
        query_kws = set(extract_keywords(query, top_k=8))

        for note, score in top_results:
            if score < min_similarity:
                continue

            note_kws = set(extract_keywords(note["content"], top_k=8))
            keyword_overlap = len(query_kws & note_kws) / max(len(query_kws), 1)

            # 최종 점수: 의미 유사도 70% + 키워드 중첩 30%
            final_score: float = round(score * 0.7 + keyword_overlap * 0.3, 4)

            entry: dict[str, Any] = dict(note)
            entry["similarity_score"] = round(score, 4)
            entry["final_score"] = final_score
            entry["matched_keywords"] = sorted(query_kws & note_kws)
            matched.append(entry)

        # 최종 점수로 정렬
        matched.sort(key=lambda x: x["final_score"], reverse=True)
        return matched[:top_k]

    def retrieve_by_keyword(
        self,
        keyword: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """키워드로 위키 노트를 검색한다 (의미 검색 보완용).

        Args:
            keyword: 검색 키워드
            top_k: 반환할 최대 노트 수

        Returns:
            키워드가 포함된 노트 리스트
        """
        kw_lower: str = keyword.lower()
        matched: list[dict[str, Any]] = []

        for note in self.notes:
            text: str = (note["title"] + " " + note["content"]).lower()
            if kw_lower in text:
                entry = dict(note)
                entry["final_score"] = 0.5
                entry["similarity_score"] = 0.5
                entry["matched_keywords"] = [keyword]
                matched.append(entry)

        matched.sort(key=lambda x: x["final_score"], reverse=True)
        return matched[:top_k]

    # ------------------------------------------------------------------
    # 공개 API: 컨텍스트 구성
    # ------------------------------------------------------------------

    def format_context(
        self,
        results: list[dict[str, Any]],
        max_chars: int = DEFAULT_CONTEXT_CHARS,
        include_links: bool = True,
    ) -> str:
        """검색 결과를 .sbrain 추론에 주입할 컨텍스트 문자열로 포맷팅한다.

        Args:
            results: retrieve()의 반환값
            max_chars: 컨텍스트 최대 문자 수
            include_links: [[Wiki Link]] 포함 여부

        Returns:
            포맷팅된 컨텍스트 문자열
        """
        if not results:
            return "관련 위키 지식을 찾을 수 없습니다."

        lines: list[str] = []
        lines.append("[관련 위키 지식]")
        lines.append("")

        total_chars: int = 0
        for i, note in enumerate(results, 1):
            title: str = note["title"]
            category: str = note["category"]
            score: float = note.get("final_score", 0.0)
            summary: str = note.get("summary", "")

            block: str = (
                f"{i}. {title} [{category}] (관련도: {score})\n"
                f"   {summary}\n"
            )

            if include_links and note.get("links"):
                links_str: str = ", ".join(note["links"][:5])
                block += f"   연관 문서: {links_str}\n"

            block += "\n"

            if total_chars + len(block) > max_chars and lines:
                break

            lines.append(block)
            total_chars += len(block)

        lines.append("[/관련 위키 지식]")
        return "\n".join(lines)

    def build_prompt(
        self,
        user_query: str,
        context: str | None = None,
        system_instruction: str | None = None,
    ) -> str:
        """위키 컨텍스트를 포함한 추론 프롬프트를 구성한다.

        .sbrain 모델에 입력할 최종 프롬프트를 생성한다.

        Args:
            user_query: 사용자 질문
            context: format_result()로 생성된 컨텍스트 (None이면 retrieve로 자동 검색)
            system_instruction: 시스템 지시문 (None이면 기본값 사용)

        Returns:
            최종 프롬프트 문자열
        """
        if system_instruction is None:
            system_instruction = (
                "너는 외장하드 안에서 자라나는 양자화 AI 두뇌이다. "
                "아래 관련 위키 지식을 참고하여 질문에 답변하라. "
                "지식에 없는 내용은 솔직히 모른다고 말하라."
            )

        if context is None:
            results = self.retrieve(user_query, top_k=DEFAULT_TOP_K)
            context = self.format_context(results)

        prompt: str = (
            f"{system_instruction}\n\n"
            f"{context}\n\n"
            f"질문: {user_query}\n\n"
            f"답변:"
        )
        return prompt

    def get_stats(self) -> dict[str, Any]:
        """지식베이스 통계를 반환한다."""
        categories: dict[str, int] = {}
        total_words: int = 0
        for note in self.notes:
            cat: str = note["category"]
            categories[cat] = categories.get(cat, 0) + 1
            total_words += note.get("word_count", 0)

        return {
            "vault_dir": str(self.vault_dir),
            "wiki_dir": str(self.wiki_dir),
            "total_notes": len(self.notes),
            "total_words": total_words,
            "categories": categories,
            "index_db": str(self.index_db),
            "semantic_json": str(self.semantic_json),
            "semantic_loaded": self.semantic is not None,
        }


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_wiki_rag(
    vault_dir: Path | str = "ai-brain/vault",
    state_dir: Path | str = "ai-brain/state",
) -> WikiRAG:
    """WikiRAG 인스턴스를 생성한다 (기본 경로 사용).

    Args:
        vault_dir: vault 루트 디렉토리
        state_dir: 상태 파일 디렉토리

    Returns:
        구성된 WikiRAG 인스턴스
    """
    return WikiRAG(vault_dir=Path(vault_dir), state_dir=Path(state_dir))


__all__ = [
    "WikiRAG",
    "create_wiki_rag",
    "parse_wiki_note",
    "DEFAULT_TOP_K",
    "DEFAULT_CONTEXT_CHARS",
]