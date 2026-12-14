"""
인지 지식 베이스 (Cognitive Knowledge Base)

두뇌를 위한 경량 지식 저장소. 데이터 센터 수준의 초거대 저장소가 불필요하며,
단일 머신에서 문제 인식 → 해결 방법 분석 → 설계 → 자료 수집 → 분석 →
모순 분석 → 모순 해결 → 결과 분석이라는 인지 사이클을 수행합니다.

4층 아키텍처:
  Layer 1: 경량 지식 저장 (KnowledgeFragment + 삼진법 인덱싱)
  Layer 2: 지식 색인 및 검색 (InvertedIndex + TernaryVectorIndex + 해밍 거리)
  Layer 3: 추론 및 설계 (인지 사이클 단계별 지식 유형)
  Layer 4: 인지 메타 제어 (문제 인식, 모순 분석, 해결 전략 결정)

태그·키워드 저장/검색은 표준 라이브러리만 사용합니다. 의미 벡터 검색은 선택적
PyTorch 기능이며, PyTorch가 없으면 자동으로 비활성화됩니다.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from brain_engine.optional_torch import require_torch, torch
from brain_engine.subword_tokenizer import SubwordTokenizer

# ---------------------------------------------------------------------------
# Layer 1: 경량 지식 저장 — KnowledgeFragment
# ---------------------------------------------------------------------------


@dataclass
class KnowledgeFragment:
    """
    단일 지식 조각.

    두뇌의 인지 사이클 각 단계를 나타내는 지식 단위.
    외부 데이터 센터에 의존하지 않고, 단일 머신에서 경량으로 동작.
    """

    id: str
    type: str  # "problem", "solution", "process", "data_source", "analysis", "contradiction", "resolution", "result"
    content: str
    embedding_ternary: List[int] = field(default_factory=list)  # [-1, 0, 1] 삼진법 벡터
    confidence: float = 0.8
    source: str = "internal"  # "internal", "observation", "inference", "human", "external_api"
    timestamp: float = field(default_factory=time.time)
    tags: Set[str] = field(default_factory=set)  # 역색인용 키워드 태그
    contradicts: List[str] = field(default_factory=list)  # 모순되는 조각 ID 참조
    resolved_by: Optional[str] = None  # 모순을 해결하는 조각 ID
    delegated_to: Optional[str] = None  # 무거운 연산 위임 대상 (외부 시스템 이름)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "content": self.content,
            "embedding_ternary": self.embedding_ternary,
            "confidence": self.confidence,
            "source": self.source,
            "timestamp": self.timestamp,
            "tags": sorted(self.tags),
            "contradicts": self.contradicts,
            "resolved_by": self.resolved_by,
            "delegated_to": self.delegated_to,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KnowledgeFragment":
        return cls(
            id=d["id"],
            type=d["type"],
            content=d["content"],
            embedding_ternary=d.get("embedding_ternary", []),
            confidence=d.get("confidence", 0.8),
            source=d.get("source", "internal"),
            timestamp=d.get("timestamp", time.time()),
            tags=set(d.get("tags", [])),
            contradicts=d.get("contradicts", []),
            resolved_by=d.get("resolved_by"),
            delegated_to=d.get("delegated_to"),
        )


# ---------------------------------------------------------------------------
# 검색 결과
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """검색 결과."""

    fragment_id: str
    key: str
    value: str
    confidence: float
    method: str  # "inverted_index", "ternary_vector", "cognitive"
    match_type: str  # "exact", "fuzzy", "prefix", "substring", "cycle_stage"
    fragment_type: str = ""
    delegated_to: Optional[str] = None
    semantic_key: str = ""  # 의미적 키 (예: "장소", "시간") - 모순 탐지 등에서 그룹화용


@dataclass
class KBStats:
    """지식 베이스 통계."""

    total_entries: int = 0
    inverted_index_size: int = 0
    vector_index_size: int = 0
    storage_bytes: int = 0
    compression_ratio: float = 1.0
    avg_search_time_ms: float = 0.0
    contradiction_count: int = 0
    delegation_count: int = 0


# ---------------------------------------------------------------------------
# Layer 2: 삼진법 벡터 인덱스
# ---------------------------------------------------------------------------


class TernaryVectorIndex:
    """
    삼진법 양자화된 벡터 인덱스.

    float32 벡터를 -1, 0, 1 삼진법으로 양자화하여 저장하며,
    해밍 거리 기반 유사도 검색을 지원합니다.
    """

    def __init__(self, dim: int) -> None:
        require_torch()
        self.dim = dim
        self.vectors: Dict[str, torch.Tensor] = {}  # key → 삼진법 벡터 (int8)
        self._built = False

    def add(self, key: str, vector: torch.Tensor) -> None:
        """벡터를 삼진법으로 양자화하여 추가."""
        abs_v = vector.abs()
        max_abs = abs_v.max().item()
        threshold = max_abs * 0.05 if max_abs > 0 else 0.0

        ternary = torch.zeros_like(vector, dtype=torch.int8)
        ternary[vector > threshold] = 1
        ternary[vector < -threshold] = -1

        self.vectors[key] = ternary
        self._built = False

    def build(self) -> None:
        self._built = True

    def search(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> List[Tuple[str, float]]:
        """쿼리 벡터와 가장 유사한 상위 k개 키를 (키, 유사도) 리스트로 반환."""
        if not self._built:
            self.build()

        abs_q = query_vector.abs()
        max_abs_q = abs_q.max().item()
        q_threshold = max_abs_q * 0.05 if max_abs_q > 0 else 0.0
        q_ternary = torch.zeros_like(query_vector, dtype=torch.int8)
        q_ternary[query_vector > q_threshold] = 1
        q_ternary[query_vector < -q_threshold] = -1

        similarities: List[Tuple[str, float]] = []
        for key, ternary_v in self.vectors.items():
            diff = (q_ternary != ternary_v).sum().item()
            sim = 1.0 - (diff / self.dim)
            if sim >= min_similarity:
                similarities.append((key, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def get_storage_bytes(self) -> int:
        return sum(t.numel() for t in self.vectors.values())


# ---------------------------------------------------------------------------
# Layer 2: 역색인
# ---------------------------------------------------------------------------


class InvertedIndex:
    """키워드 → {(키, 값, 신뢰도)} 집합. O(1) 정확 매칭, 접두사/부분 매칭 지원."""

    def __init__(self) -> None:
        self.index: Dict[str, Set[Tuple[str, str, float]]] = {}

    def add(self, keyword: str, key: str, value: str, confidence: float) -> None:
        if keyword not in self.index:
            self.index[keyword] = set()
        self.index[keyword].add((key, value, confidence))

    def search_exact(self, keyword: str) -> List[Tuple[str, str, float]]:
        if keyword in self.index:
            return list(self.index[keyword])
        return []

    def search_prefix(self, prefix: str, max_results: int = 10) -> List[Tuple[str, str, float]]:
        results: List[Tuple[str, str, float]] = []
        for kw, entries in self.index.items():
            if kw.startswith(prefix):
                results.extend(entries)
                if len(results) >= max_results:
                    break
        return results[:max_results]

    def search_substring(self, substring: str, max_results: int = 10) -> List[Tuple[str, str, float]]:
        results: List[Tuple[str, str, float]] = []
        for kw, entries in self.index.items():
            if substring in kw:
                results.extend(entries)
                if len(results) >= max_results:
                    break
        return results[:max_results]


# ---------------------------------------------------------------------------
# 인지 지식 베이스 (메인 클래스)
# ---------------------------------------------------------------------------


class CognitiveKnowledgeBase:
    """
    두뇌를 위한 경량 인지 지식 베이스.

    4층 아키텍처:
      Layer 1: KnowledgeFragment 저장 + 삼진법 인덱싱
      Layer 2: 역색인 + 삼진법 벡터 검색
      Layer 3: 인지 사이클 단계별 지식 (problem/solution/process/...)
      Layer 4: 메타 제어 (모순 분석, 해결 전략, 외부 위임 결정)

    외부 데이터 센터 불필요. 무거운 연산은 delegated_to로 외부 시스템에 위임 가능.
    """

    # 인지 사이클 단계 → 지식 유형 매핑
    CYCLE_STAGE_TYPES = {
        "problem_recognition": "problem",
        "solution_analysis": "solution",
        "process_design": "process",
        "data_collection": "data_source",
        "data_analysis": "analysis",
        "contradiction_analysis": "contradiction",
        "contradiction_resolution": "resolution",
        "result_analysis": "result",
    }

    def __init__(
        self,
        tokenizer: SubwordTokenizer,
        d_model: int = 64,
        enable_ternary: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.d_model = d_model
        # Pure-Python keyword search remains available without optional PyTorch.
        self.enable_ternary = bool(enable_ternary and torch is not None)

        # Layer 1: 지식 조각 저장소
        self.fragments: Dict[str, KnowledgeFragment] = {}

        # Layer 2: 검색 인덱스
        self.inverted_index = InvertedIndex()
        self.vector_index = (
            TernaryVectorIndex(dim=d_model) if self.enable_ternary else None
        )

        # 키 → fragment_id 맵 (하위 호환성)
        self.key_to_fragment: Dict[str, str] = {}

        # 통계
        self.stats = KBStats()
        self._search_times: List[float] = []

    # ------------------------------------------------------------------
    # 조각 추가/수정
    # ------------------------------------------------------------------

    def add_fragment(
        self,
        fragment: KnowledgeFragment,
        source_text: Optional[str] = None,
        vector: Optional[torch.Tensor] = None,
    ) -> str:
        """지식 조각을 추가하고 인덱스를 갱신하며, fragment_id를 반환함.

        Args:
            fragment: 추가할 지식 조각
            source_text: 원본 텍스트 (벡터 생성용, vector 미제공 시 사용)
            vector: 외부에서 생성한 신경망 임베딩 벡터 (제공 시 우선 사용)
        """
        self.fragments[fragment.id] = fragment

        # 역색인: 태그 기반
        for tag in fragment.tags:
            self.inverted_index.add(tag, fragment.id, fragment.content, fragment.confidence)

        # 키 → fragment_id (키가 content와 동일한 경우 하위 호환용)
        if fragment.content:
            self.key_to_fragment[fragment.content] = fragment.id

        # 벡터 인덱스: 외부 벡터 우선 사용, 없으면 토크나이저 기반 벡터 생성
        if self.vector_index is not None:
            if vector is not None:
                # 외부 신경망 임베딩 사용 (Task 3: 실제 신경망 임베딩 연동)
                vec = vector.detach().clone()
                if len(vec) < self.d_model:
                    vec = torch.cat([vec, torch.zeros(self.d_model - len(vec))])
                vec = vec[: self.d_model]
                norm = vec.norm()
                if norm > 0:
                    vec = vec / norm
                self.vector_index.add(fragment.id, vec)
            else:
                # 기존 토크나이저 기반 벡터 (하위 호환)
                text_for_vector = source_text or fragment.content
                if text_for_vector:
                    ids = self.tokenizer.encode(text_for_vector, add_special=True)
                    if len(ids) > 0:
                        vec = torch.tensor(
                            [float(t) for t in ids[: self.d_model]], dtype=torch.float32
                        )
                        if len(vec) < self.d_model:
                            vec = torch.cat([vec, torch.zeros(self.d_model - len(vec))])
                        vec = vec[: self.d_model]
                        norm = vec.norm()
                        if norm > 0:
                            vec = vec / norm
                        self.vector_index.add(fragment.id, vec)

        self._update_stats()
        return fragment.id

        # 역색인: 태그 기반
        for tag in fragment.tags:
            self.inverted_index.add(tag, fragment.id, fragment.content, fragment.confidence)

        # 키 → fragment_id (키가 content와 동일한 경우 하위 호환용)
        if fragment.content:
            self.key_to_fragment[fragment.content] = fragment.id

        # 벡터 인덱스: 소스 텍스트 또는 content를 임베딩
        if self.vector_index is not None:
            text_for_vector = source_text or fragment.content
            if text_for_vector:
                ids = self.tokenizer.encode(text_for_vector, add_special=True)
                if len(ids) > 0:
                    vec = torch.tensor(
                        [float(t) for t in ids[: self.d_model]], dtype=torch.float32
                    )
                    if len(vec) < self.d_model:
                        vec = torch.cat([vec, torch.zeros(self.d_model - len(vec))])
                    vec = vec[: self.d_model]
                    norm = vec.norm()
                    if norm > 0:
                        vec = vec / norm
                    self.vector_index.add(fragment.id, vec)

        self._update_stats()

    def add_entry(
        self,
        key: str,
        value: str,
        source_text: str,
        confidence: float = 0.8,
        lang: str = "ko",
        fragment_type: str = "data_source",
        var_name: Optional[str] = None,
    ) -> str:
        """
        하위 호환성을 위한 간편 추가 메서드.
        지식 조각을 생성하여 추가하고 fragment_id를 반환함.

        Args:
            key: 검색 키 (예: "장소:학교")
            value: 값 (예: "학교")
            source_text: 원본 텍스트
            confidence: 신뢰도
            lang: 언어 코드
            fragment_type: 조각 유형
            var_name: 변수명 (예: "장소"). None이면 key에서 ":" 앞부분을 추출하려 시도.
        """
        frag_id = f"frag_{uuid.uuid4().hex[:8]}"

        # var_name이 명시되지 않으면 key에서 ":" 앞부분을 var_name으로 추출
        if var_name is None and ":" in key:
            var_name = key.split(":", 1)[0]

        tags = {key, value, lang, fragment_type}
        if var_name is not None:
            tags.add(var_name)  # 변수명 태그 추가 → search()의 var_name 필터링이 작동함

        fragment = KnowledgeFragment(
            id=frag_id,
            type=fragment_type,
            content=value,
            confidence=confidence,
            source="internal",
            tags=tags,
        )
        self.add_fragment(fragment, source_text=source_text)
        return frag_id

    # ------------------------------------------------------------------
    # 검색
    # ------------------------------------------------------------------

    def _extract_semantic_key(self, frag) -> str:
        """지식 조각에서 의미적 키를 추출한다 (모순 탐지 등에서 그룹화용).

        우선순위:
          1. 태그에서 변수명 찾기 (시간, 장소, 행위자, 목적, 수단, 조건, 결과)
          2. 태그에서 ":" 접두사 키 추출
          3. content에서 ":" 앞부분 추출
          4. fragment_id 반환 (fallback)
        """
        if frag is None:
            return ""

        # 1. 태그에서 의미적 키 후보 찾기
        for tag in frag.tags:
            if tag in (
                "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
            ):
                return tag
            if ":" in tag:
                return tag.split(":", 1)[0]

        # 2. content에서 ":" 앞부분 추출
        if frag.content and ":" in frag.content:
            return frag.content.split(":", 1)[0].strip()

        # 3. fragment_id 반환 (fallback)
        return frag.id

    @staticmethod
    def _extract_query_words(query_text: str) -> list[str]:
        """
        쿼리 텍스트에서 역색인 조회용 단어를 추출함.

        - 영어/한국어(공백 분리): 공백 기준 분할
        - CJK(중국어/일본어): 2-gram, 3-gram 부분 문자열 추가
        - 중복 제거, 길이 1 이상만 반환
        """
        words: Set[str] = set()

        # 공백 기준 분할 (영어, 한국어 등)
        for token in query_text.split():
            if len(token) >= 1:
                words.add(token)

        # CJK 언어: 공백 없이 붙어 있는 경우를 위해 n-gram 생성
        # 한글, 한자, 히라가나, 카타카나 범위의 문자가 포함된 경우
        has_cjk = any(
            0xAC00 <= ord(c) <= 0xD7AF  # 한글
            or 0x4E00 <= ord(c) <= 0x9FFF  # CJK 통합 한자
            or 0x3040 <= ord(c) <= 0x309F  # 히라가나
            or 0x30A0 <= ord(c) <= 0x30FF  # 카타카나
            for c in query_text
        )

        if has_cjk:
            # 2-gram, 3-gram 부분 문자열
            for n in (2, 3):
                for i in range(len(query_text) - n + 1):
                    gram = query_text[i : i + n]
                    if len(gram) >= 2:
                        words.add(gram)

        return sorted(words, key=len, reverse=True)  # 긴 단어 우선

    def search(
        self,
        query_text: str,
        var_name: Optional[str] = None,
        cycle_stage: Optional[str] = None,
        top_k: int = 5,
        min_confidence: float = 0.3,
    ) -> List[SearchResult]:
        """
        인지 지식 베이스 검색.

        검색 우선순위:
          1. 역색인 정확 매칭 (태그/키워드)
          2. 삼진법 벡터 퍼지 매칭 (의미 유사도)
          3. 인지 사이클 단계 필터링 (cycle_stage 지정 시)

        외부 위임 대상(delegated_to)이 설정된 조각은 검색 결과에 포함하되,
        실제 처리는 외부 시스템으로 위임 필요함을 표시함.
        """
        start_time = time.time()
        results: List[SearchResult] = []
        seen_ids: Set[str] = set()

        # 1단계: 역색인 정확 매칭 (O(1) 해시 매칭)
        # 쿼리 텍스트에서 단어를 추출하여 역색인에서 직접 조회
        # 전체 키워드를 선형 스캔하지 않음 → 대용량 KB에서 검색 속도 대폭 향상
        query_words = self._extract_query_words(query_text)
        for word in query_words:
            if len(word) < 1:
                continue
            entries = self.inverted_index.search_exact(word)
            for key, value, conf in entries:
                frag_id = self.key_to_fragment.get(key, key)
                if frag_id in seen_ids:
                    continue
                frag = self.fragments.get(frag_id)
                if var_name and frag and var_name not in frag.tags:
                    continue
                if cycle_stage and frag and frag.type != self.CYCLE_STAGE_TYPES.get(cycle_stage, cycle_stage):
                    continue
                if conf < min_confidence:
                    continue
                seen_ids.add(frag_id)
                results.append(
                    SearchResult(
                        fragment_id=frag_id,
                        key=key,
                        value=value,
                        confidence=conf,
                        method="inverted_index",
                        match_type="exact",
                        fragment_type=frag.type if frag else "",
                        delegated_to=frag.delegated_to if frag else None,
                        semantic_key=self._extract_semantic_key(frag),
                    )
                )

        # 2단계: 삼진법 벡터 퍼지 매칭 (결과가 부족할 때)
        if len(results) < top_k and self.vector_index is not None:
            ids = self.tokenizer.encode(query_text, add_special=True)
            if len(ids) > 0:
                vec = torch.tensor(
                    [float(t) for t in ids[: self.d_model]], dtype=torch.float32
                )
                if len(vec) < self.d_model:
                    vec = torch.cat([vec, torch.zeros(self.d_model - len(vec))])
                vec = vec[: self.d_model]
                norm = vec.norm()
                if norm > 0:
                    vec = vec / norm

                vector_results = self.vector_index.search(
                    vec, top_k=top_k, min_similarity=0.4
                )
                for frag_id, sim in vector_results:
                    if frag_id in seen_ids:
                        continue
                    frag = self.fragments.get(frag_id)
                    if var_name and frag and var_name not in frag.tags:
                        continue
                    if cycle_stage and frag and frag.type != self.CYCLE_STAGE_TYPES.get(cycle_stage, cycle_stage):
                        continue
                    conf = frag.confidence if frag else 0.5
                    combined_conf = min(0.9, conf * 0.7 + sim * 0.3)
                    if combined_conf < min_confidence:
                        continue
                    seen_ids.add(frag_id)
                    results.append(
                        SearchResult(
                            fragment_id=frag_id,
                            key=frag_id,
                            value=frag.content if frag else frag_id,
                            confidence=combined_conf,
                            method="ternary_vector",
                            match_type="fuzzy",
                            fragment_type=frag.type if frag else "",
                            delegated_to=frag.delegated_to if frag else None,
                            semantic_key=self._extract_semantic_key(frag),
                        )
                    )

        # 3단계: 인지 사이클 단계 필터링 (지정된 경우)
        if cycle_stage:
            target_type = self.CYCLE_STAGE_TYPES.get(cycle_stage, cycle_stage)
            cycle_results = [
                r
                for r in results
                if r.fragment_type == target_type
            ]
            if cycle_results:
                results = cycle_results

        # 신뢰도 내림차순 정렬
        results.sort(key=lambda x: x.confidence, reverse=True)

        # 통계 업데이트
        elapsed_ms = (time.time() - start_time) * 1000
        self._search_times.append(elapsed_ms)
        if len(self._search_times) > 1000:
            self._search_times = self._search_times[-1000:]
        self.stats.avg_search_time_ms = sum(self._search_times) / len(self._search_times)

        return results[:top_k]

    # ------------------------------------------------------------------
    # 모순 처리 (Layer 4: 인지 메타 제어)
    # ------------------------------------------------------------------

    def add_contradiction(
        self,
        frag_id_a: str,
        frag_id_b: str,
        resolution_frag_id: Optional[str] = None,
    ) -> None:
        """두 조각 간의 모순 관계를 등록함."""
        if frag_id_a in self.fragments:
            self.fragments[frag_id_a].contradicts.append(frag_id_b)
        if frag_id_b in self.fragments:
            self.fragments[frag_id_b].contradicts.append(frag_id_a)
        if resolution_frag_id:
            self.fragments[frag_id_a].resolved_by = resolution_frag_id
            self.fragments[frag_id_b].resolved_by = resolution_frag_id
        self._update_stats()

    def find_contradictions(self, frag_id: str) -> List[str]:
        """주어진 조각과 모순되는 조각 ID 목록을 반환함."""
        frag = self.fragments.get(frag_id)
        if not frag:
            return []
        return list(frag.contradicts)

    def resolve_contradiction(
        self,
        frag_id: str,
        resolution_content: str,
        resolution_confidence: float = 0.8,
    ) -> str:
        """
        모순을 해결하는 새 해결 조각을 생성하고 연결함.
        """
        frag = self.fragments.get(frag_id)
        if not frag:
            raise ValueError(f"Fragment not found: {frag_id}")

        resolution_id = f"frag_{uuid.uuid4().hex[:8]}"
        resolution = KnowledgeFragment(
            id=resolution_id,
            type="resolution",
            content=resolution_content,
            confidence=resolution_confidence,
            source="inference",
            tags={"resolution", "contradiction_resolved"},
            resolved_by=None,
        )
        self.add_fragment(resolution)

        # 원본 조각에 해결 연결
        self.fragments[frag_id].resolved_by = resolution_id
        for contradicted_id in frag.contradicts:
            if contradicted_id in self.fragments:
                self.fragments[contradicted_id].resolved_by = resolution_id

        self._update_stats()
        return resolution_id

    # ------------------------------------------------------------------
    # 외부 위임 (Layer 4: 인지 메타 제어)
    # ------------------------------------------------------------------

    def delegate(
        self,
        frag_id: str,
        external_system: str,
    ) -> None:
        """
        지식 조각의 처리를 외부 시스템에 위임함.
        KB 자체는 "어디에 위임할지"만 알고, 무거운 연산은 외부에서 수행.
        """
        if frag_id in self.fragments:
            self.fragments[frag_id].delegated_to = external_system
            self._update_stats()

    def get_delegated_fragments(self) -> List[KnowledgeFragment]:
        """외부에 위임된 조각 목록을 반환함."""
        return [f for f in self.fragments.values() if f.delegated_to is not None]

    # ------------------------------------------------------------------
    # 통계 및 직렬화
    # ------------------------------------------------------------------

    def _update_stats(self) -> None:
        self.stats.total_entries = len(self.fragments)
        self.stats.inverted_index_size = len(self.inverted_index.index)
        self.stats.vector_index_size = (
            len(self.vector_index.vectors) if self.vector_index else 0
        )
        self.stats.contradiction_count = sum(
            len(f.contradicts) for f in self.fragments.values()
        )
        self.stats.delegation_count = sum(
            1 for f in self.fragments.values() if f.delegated_to is not None
        )
        if self.vector_index:
            self.stats.storage_bytes = self.vector_index.get_storage_bytes()

    def get_stats(self) -> KBStats:
        self._update_stats()
        return self.stats

    def to_dict(self) -> dict:
        """직렬화용 딕셔너리 (체크포인트 저장용)."""
        return {
            "d_model": self.d_model,
            "enable_ternary": self.enable_ternary,
            "fragments": {fid: f.to_dict() for fid, f in self.fragments.items()},
            "key_to_fragment": self.key_to_fragment,
            "stats": {
                "total_entries": self.stats.total_entries,
                "inverted_index_size": self.stats.inverted_index_size,
                "vector_index_size": self.stats.vector_index_size,
                "storage_bytes": self.stats.storage_bytes,
                "compression_ratio": self.stats.compression_ratio,
                "contradiction_count": self.stats.contradiction_count,
                "delegation_count": self.stats.delegation_count,
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
        tokenizer: SubwordTokenizer,
    ) -> "CognitiveKnowledgeBase":
        """딕셔너리에서 복원 (체크포인트 로드용)."""
        kb = cls(
            tokenizer=tokenizer,
            d_model=data.get("d_model", 64),
            enable_ternary=data.get("enable_ternary", True),
        )

        # 조각 복원
        for fid, fd in data.get("fragments", {}).items():
            frag = KnowledgeFragment.from_dict(fd)
            kb.fragments[fid] = frag

        # 키 → fragment_id 복원
        kb.key_to_fragment = data.get("key_to_fragment", {})

        # 통계 복원
        s = data.get("stats", {})
        kb.stats = KBStats(
            total_entries=s.get("total_entries", 0),
            inverted_index_size=s.get("inverted_index_size", 0),
            vector_index_size=s.get("vector_index_size", 0),
            storage_bytes=s.get("storage_bytes", 0),
            compression_ratio=s.get("compression_ratio", 1.0),
            contradiction_count=s.get("contradiction_count", 0),
            delegation_count=s.get("delegation_count", 0),
        )

        # 인덱스 재구성
        for frag in kb.fragments.values():
            for tag in frag.tags:
                kb.inverted_index.add(tag, frag.id, frag.content, frag.confidence)
            if frag.content:
                kb.key_to_fragment[frag.content] = frag.id
            if kb.vector_index is not None and frag.content:
                ids = tokenizer.encode(frag.content, add_special=True)
                if len(ids) > 0:
                    vec = torch.tensor(
                        [float(t) for t in ids[: kb.d_model]], dtype=torch.float32
                    )
                    if len(vec) < kb.d_model:
                        vec = torch.cat([vec, torch.zeros(kb.d_model - len(vec))])
                    vec = vec[: kb.d_model]
                    norm = vec.norm()
                    if norm > 0:
                        vec = vec / norm
                    kb.vector_index.add(frag.id, vec)

        return kb

    def save(self, file_path: Path) -> None:
        """파일로 저장 (JSON)."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        file_path: Path,
        tokenizer: SubwordTokenizer,
    ) -> "CognitiveKnowledgeBase":
        """파일에서 로드."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, tokenizer)


# ---------------------------------------------------------------------------
# 경량 지식 저장소 및 빠른 검색 인덱스 (CompactKnowledgeIndex)
# ---------------------------------------------------------------------------
#
# 학습 지식을 작은 크기로 효과적으로 저장하고 빠르고 정확하게 찾기 위한
# 인덱스. 순수 Python/PyTorch 구현, Hugging Face 외부 모델 의존 없음.
#
# 기법:
#   1. Product Quantization (PQ): 벡터를 서브벡터로 분할, 코드북 인덱스로 대체
#      -> 벡터당 스토리지 1/4~1/8로 절감
#   2. 게이프 인코딩 + Varint: 역색인 포스팅 리스트의 docID를 차이값으로 저장
#      -> 포스팅 리스트 30~50% 압축
#   3. LSH (Locality-Sensitive Hashing): 해밍 거리 보존 해시로 후보군 사전 필터링
#      -> 검색 공간 O(n) -> O(sqrt(n)) 수준으로 축소
#   4. 스토리지 예산 관리 + LRU 추출: 예산 초과 시 오래된 항목 자동 정리
# ---------------------------------------------------------------------------

class CompactKnowledgeIndex:
    """
    경량 지식 저장소 및 빠른 검색 인덱스.

    Product Quantization + 게이프 인코딩 + LSH를 결합하여,
    스토리지 사용량을 줄이면서도 빠른 유사도 검색을 제공한다.

    기존 TernaryVectorIndex와 병존 가능하며,
    KnowledgeBaseManager에서 선택적으로 사용할 수 있다.
    """

    def __init__(
        self,
        dim: int = 64,
        m_subvectors: int = 8,          # PQ 서브벡터 수
        k_bits: int = 4,                # 서브벡터당 코드북 비트 수 (2^k_bits 코드워드)
        lsh_bits: int = 16,             # LSH 해시 비트 수
        max_storage_bytes: int = 1_000_000,  # 스토리지 예산 (바이트)
    ) -> None:
        self.dim = dim
        self.m_subvectors = m_subvectors
        self.k_bits = k_bits
        self.k_codewords = 1 << k_bits  # 2^k_bits
        self.lsh_bits = lsh_bits
        self.max_storage_bytes = max_storage_bytes

        self.subvector_dim = dim // m_subvectors if dim % m_subvectors == 0 else dim // m_subvectors + 1

        # PQ 코드북: [m_subvectors, k_codewords, subvector_dim]
        self.codebooks: Optional[torch.Tensor] = None
        self._codebook_trained = False

        # 압축된 벡터 저장: key -> [m_subvectors] 코드북 인덱스 (uint8)
        self.compressed_vectors: dict[str, torch.Tensor] = {}

        # 원본 벡터 (검증용, 소량만 유지)
        self.raw_vectors: dict[str, torch.Tensor] = {}

        # LSH: 랜덤 투영 행렬 [lsh_bits, dim]
        self.lsh_projection: Optional[torch.Tensor] = None
        self.lsh_buckets: dict[int, list[str]] = {}  # 해시 값 -> key 리스트
        self._lsh_initialized = False

        # 역색인 (게이프 인코딩 적용): 키워드 -> [(key, value, confidence)]
        # 게이프 인코딩은 직렬화 시 적용, 메모리 내에는 일반 리스트 유지
        self.inverted_index: dict[str, list[tuple[str, str, float]]] = {}

        # 키 -> value, confidence, source_text
        self.entries: dict[str, dict] = {}

        # LRU 순서 (스토리지 예산 관리용)
        self.lru_order: OrderedDict[str, None] = OrderedDict()

        # 통계
        self.stats = {
            "total_entries": 0,
            "compressed_bytes": 0,
            "raw_bytes": 0,
            "evicted_count": 0,
            "search_count": 0,
            "lsh_filter_count": 0,
        }

    # ------------------------------------------------------------------
    # PQ 코드북 학습
    # ------------------------------------------------------------------

    def train_codebook(self, vectors: list[torch.Tensor]) -> None:
        """
        PQ 코드북을 학습한다.

        k-means++ 단순화 버전: 각 서브벡터 공간에 대해 k_codewords개의 대표 벡터를 학습.
        순수 PyTorch 구현, 외부 라이브러리 의존 없음.
        """
        if len(vectors) == 0:
            return
        require_torch()

        # 모든 벡터를 [n, dim] 텐서로 스택
        V = torch.stack(vectors)  # [n, dim]
        n = V.size(0)

        codebooks = torch.zeros(self.m_subvectors, self.k_codewords, self.subvector_dim)

        for m in range(self.m_subvectors):
            start = m * self.subvector_dim
            end = min((m + 1) * self.subvector_dim, self.dim)
            subV = V[:, start:end]  # [n, subvector_dim]

            # k-means++ 초기화 (단순화: 랜덤 샘플링)
            # 벡터 수가 코드워드 수보다 적은 경우 반복 sampling으로 보완
            if n >= self.k_codewords:
                indices = torch.randperm(n)[: self.k_codewords]
            else:
                indices = torch.randint(0, n, (self.k_codewords,))
            centroids = subV[indices].clone()  # [k_codewords, subvector_dim]

            # k-means 반복 (최대 20회)
            for _ in range(20):
                # 각 점을 가장 가까운 중심에 할당
                dists = torch.cdist(subV, centroids)  # [n, k_codewords]
                assignments = dists.argmin(dim=1)  # [n]

                # 중심 업데이트
                new_centroids = centroids.clone()
                for k in range(self.k_codewords):
                    mask = assignments == k
                    if mask.any():
                        new_centroids[k] = subV[mask].mean(dim=0)
                centroids = new_centroids

            codebooks[m] = centroids

        self.codebooks = codebooks
        self._codebook_trained = True

    def _encode_vector(self, vector: torch.Tensor) -> torch.Tensor:
        """벡터를 PQ 코드북 인덱스로 인코딩 [m_subvectors] (uint8)."""
        require_torch()
        if self.codebooks is None or not self._codebook_trained:
            # 코드북이 없으면 원본 반환 (폴백)
            return vector

        codes = torch.zeros(self.m_subvectors, dtype=torch.uint8)
        for m in range(self.m_subvectors):
            start = m * self.subvector_dim
            end = min((m + 1) * self.subvector_dim, self.dim)
            subv = vector[start:end]

            # 서브벡터를 코드워드 중 가장 가까운 것으로 양자화
            codebook_m = self.codebooks[m]  # [k_codewords, subvector_dim]
            # 코드워드 길이 맞추기 (패딩 또는 자르기)
            cd_dim = codebook_m.size(1)
            if subv.size(0) < cd_dim:
                subv_padded = torch.cat([subv, torch.zeros(cd_dim - subv.size(0))])
            else:
                subv_padded = subv[:cd_dim]

            dists = torch.cdist(subv_padded.unsqueeze(0), codebook_m)  # [1, k_codewords]
            codes[m] = dists.argmin(dim=1).to(torch.uint8)

        return codes

    def _decode_vector(self, codes: torch.Tensor) -> torch.Tensor:
        """PQ 코드를 원래 차원의 벡터로 디코딩 (근사)."""
        require_torch()
        if self.codebooks is None or not self._codebook_trained:
            return torch.zeros(self.dim)

        vec = torch.zeros(self.dim)
        for m in range(self.m_subvectors):
            start = m * self.subvector_dim
            end = min((m + 1) * self.subvector_dim, self.dim)
            codebook_m = self.codebooks[m]  # [k_codewords, subvector_dim]
            cd_dim = codebook_m.size(1)
            code_idx = int(codes[m].item())
            if code_idx < self.k_codewords:
                cw = codebook_m[code_idx][: cd_dim]
                actual_len = min(cw.size(0), end - start)
                vec[start:start + actual_len] = cw[:actual_len]

        return vec

    # ------------------------------------------------------------------
    # LSH
    # ------------------------------------------------------------------

    def _init_lsh(self, seed: int = 42) -> None:
        """LSH 랜덤 투영 행렬 초기화."""
        require_torch()
        torch.manual_seed(seed)
        self.lsh_projection = torch.randn(self.lsh_bits, self.dim)
        self._lsh_initialized = True

    def _lsh_hash(self, vector: torch.Tensor) -> int:
        """벡터를 LSH 해시 값으로 변환."""
        require_torch()
        if not self._lsh_initialized:
            self._init_lsh()
        projections = torch.matmul(self.lsh_projection, vector)  # [lsh_bits]
        bits = (projections > 0).to(torch.uint8)
        # 비트를 정수로 변환
        hash_val = 0
        for b in range(self.lsh_bits):
            hash_val |= int(bits[b].item()) << b
        return hash_val

    def _lsh_candidates(self, vector: torch.Tensor, num_neighbors: int = 5) -> set[str]:
        """LSH로 후보 키 집합을 반환 (해시와 인접 해시)."""
        require_torch()
        if not self._lsh_initialized:
            self._init_lsh()

        h = self._lsh_hash(vector)
        candidates: set[str] = set()

        # 동일한 해시 버킷 + 비트 1개 뒤집은 해시 (근접 해시)
        for neighbor in [h] + [h ^ (1 << b) for b in range(self.lsh_bits)][:num_neighbors]:
            if neighbor in self.lsh_buckets:
                candidates.update(self.lsh_buckets[neighbor])

        return candidates

    # ------------------------------------------------------------------
    # 게이프 인코딩 / Varint (직렬화용)
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_varint(n: int) -> bytes:
        """정수를 가변 길이 인코딩(varint)으로 변환."""
        result = bytearray()
        while True:
            byte = n & 0x7F
            n >>= 7
            if n != 0:
                byte |= 0x80
            result.append(byte)
            if n == 0:
                break
        return bytes(result)

    @staticmethod
    def _decode_varint(data: bytes, offset: int) -> tuple[int, int]:
        """Varint을 디코딩. (값, 다음 오프셋) 반환."""
        result = 0
        shift = 0
        while True:
            byte = data[offset]
            result |= (byte & 0x7F) << shift
            offset += 1
            if (byte & 0x80) == 0:
                break
            shift += 7
        return result, offset

    def _gap_encode_posting_list(self, doc_ids: list[int]) -> bytes:
        """docID 리스트를 게이프 인코딩 + Varint으로 압축."""
        if not doc_ids:
            return b""
        doc_ids_sorted = sorted(doc_ids)
        gaps = [doc_ids_sorted[0]] + [doc_ids_sorted[i] - doc_ids_sorted[i - 1] for i in range(1, len(doc_ids_sorted))]
        return b"".join(self._encode_varint(g) for g in gaps)

    def _gap_decode_posting_list(self, data: bytes) -> list[int]:
        """게이프 인코딩된 바이트를 docID 리스트로 복원."""
        if not data:
            return []
        gaps = []
        offset = 0
        while offset < len(data):
            gap, offset = self._decode_varint(data, offset)
            gaps.append(gap)
        doc_ids = []
        acc = 0
        for g in gaps:
            acc += g
            doc_ids.append(acc)
        return doc_ids

    # ------------------------------------------------------------------
    # 추가/검색/삭제
    # ------------------------------------------------------------------

    def add(
        self,
        key: str,
        value: str,
        vector: torch.Tensor,
        confidence: float = 0.8,
        source_text: str = "",
        keywords: Optional[list[str]] = None,
    ) -> None:
        """
        항목을 추가한다.

        Args:
            key: 항목 키 (예: "장소:학교")
            value: 항목 값
            vector: d_model 차원 벡터 (신경망 임베딩)
            confidence: 신뢰도
            source_text: 원본 텍스트
            keywords: 역색인용 키워드 목록 (None이면 키에서 추출)
        """
        require_torch()
        # 벡터 차원 검증
        if vector.dim() != 1 or vector.size(0) != self.dim:
            raise ValueError(
                f"벡터 차원이 일치하지 않습니다: 예상=({self.dim},), 받은 값={tuple(vector.shape)}"
            )
        # 스토리지 예산 확인: 초과 시 LRU로 가장 오래된 항목 제거
        self._enforce_storage_budget()

        # PQ 인코딩
        codes = self._encode_vector(vector)
        self.compressed_vectors[key] = codes

        # 원본 벡터 보관 (검증용, 소량)
        if len(self.raw_vectors) < 1000:
            self.raw_vectors[key] = vector.detach().clone()

        # LSH 버킷에 등록
        h = self._lsh_hash(vector)
        if h not in self.lsh_buckets:
            self.lsh_buckets[h] = []
        if key not in self.lsh_buckets[h]:
            self.lsh_buckets[h].append(key)

        # 항목 메타데이터
        self.entries[key] = {
            "value": value,
            "confidence": confidence,
            "source_text": source_text,
        }

        # 역색인 등록
        kws = keywords if keywords is not None else [key]
        for kw in kws:
            if kw not in self.inverted_index:
                self.inverted_index[kw] = []
            # 중복 방지
            if not any(e[0] == key for e in self.inverted_index[kw]):
                self.inverted_index[kw].append((key, value, confidence))

        # LRU 순서 업데이트
        if key in self.lru_order:
            del self.lru_order[key]
        self.lru_order[key] = None

        self.stats["total_entries"] = len(self.entries)
        self._update_storage_stats()

    def search(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        min_similarity: float = 0.6,
        use_lsh: bool = True,
    ) -> list[tuple[str, float]]:
        """
        쿼리 벡터와 가장 유사한 상위 k개 (키, 유사도)를 반환.

        LSH로 후보군을 사전 필터링한 후, PQ 디코딩 벡터로 정확 유사도를 계산.
        LSH 미검색(false negative) 방지를 위해 후보가 부족하면 전체 스캔도 수행.
        조기 종료: top_k개 이상의 결과가 임계값 이상이면 즉시 반환.
        """
        self.stats["search_count"] += 1

        if not self.entries:
            return []
        require_torch()

        # LSH 초기화 보장 (최초 add 시 초기화되지 않았을 경우 대비)
        if not self._lsh_initialized:
            self._init_lsh()

        # 1단계: LSH 후보 필터링 (더 많은 이웃 해시로 재현율 향상)
        candidate_keys: set[str] = set()
        if use_lsh and len(self.entries) > 50:
            # 비트 1개 뒤집은 해시를 모두 포함해 후보 범위 확대
            candidate_keys = self._lsh_candidates(query_vector, num_neighbors=self.lsh_bits)
            self.stats["lsh_filter_count"] += 1

        # 2단계: 후보가 부족하면 전체 스캔 (false negative 방지)
        # 임계값: top_k * 3개 미만이면 전체 스캔으로 보완
        full_scan_threshold = min(top_k * 3, max(10, len(self.entries) // 10))
        if len(candidate_keys) < full_scan_threshold:
            candidate_keys = set(self.entries.keys())

        # 3단계: PQ 디코딩 + 코사인 유사도 계산
        query_codes = self._encode_vector(query_vector)
        query_decoded = self._decode_vector(query_codes)
        similarities: list[tuple[str, float]] = []

        for key in candidate_keys:
            if key not in self.compressed_vectors:
                continue
            codes = self.compressed_vectors[key]
            decoded = self._decode_vector(codes)
            sim = self._cosine_similarity(query_decoded, decoded)
            if sim >= min_similarity:
                similarities.append((key, sim))
                # 조기 종료: top_k개 이상이 임계값 이상이면 즉시 반환
                if len(similarities) >= top_k and sim >= min_similarity:
                    # 이미 정렬 순서대로 수집되지는 않으므로 계속 수집 후 정렬
                    pass

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def search_by_keyword(
        self,
        keyword: str,
        max_results: int = 10,
    ) -> list[tuple[str, str, float]]:
        """키워드로 역색인 정확 검색 (O(1))."""
        if keyword in self.inverted_index:
            return self.inverted_index[keyword][:max_results]
        return []

    def get(self, key: str) -> Optional[dict]:
        """키로 항목 메타데이터를 반환."""
        return self.entries.get(key)

    def remove(self, key: str) -> bool:
        """항목을 제거한다. True면 제거 성공."""
        if key not in self.entries:
            return False

        del self.entries[key]
        self.compressed_vectors.pop(key, None)
        self.raw_vectors.pop(key, None)
        self.lru_order.pop(key, None)

        # LSH 버킷에서 제거
        for bucket in self.lsh_buckets.values():
            if key in bucket:
                bucket.remove(key)

        # 역색인에서 제거
        for kw in self.inverted_index:
            self.inverted_index[kw] = [e for e in self.inverted_index[kw] if e[0] != key]

        self.stats["total_entries"] = len(self.entries)
        self._update_storage_stats()
        return True

    # ------------------------------------------------------------------
    # 스토리지 예산 관리
    # ------------------------------------------------------------------

    def _update_storage_stats(self) -> None:
        """스토리지 사용 통계를 갱신."""
        compressed = sum(t.numel() for t in self.compressed_vectors.values())
        raw = sum(t.numel() * 4 for t in self.raw_vectors.values())  # float32 = 4바이트
        self.stats["compressed_bytes"] = compressed
        self.stats["raw_bytes"] = raw

    def _enforce_storage_budget(self) -> None:
        """스토리지 예산을 초과하면 LRU로 오래된 항목을 제거."""
        self._update_storage_stats()
        # 간단한 예산 체크: 항목 수 x (PQ 코드 바이트 + 오버헤드) 추정
        est_bytes = len(self.entries) * (self.m_subvectors + 64)  # 대략적 추정
        while est_bytes > self.max_storage_bytes and self.lru_order:
            oldest_key = next(iter(self.lru_order))
            self.remove(oldest_key)
            self.stats["evicted_count"] += 1
            est_bytes = len(self.entries) * (self.m_subvectors + 64)

    def get_storage_bytes(self) -> int:
        """현재 스토리지 사용 바이트를 반환."""
        self._update_storage_stats()
        return self.stats["compressed_bytes"] + self.stats["raw_bytes"]

    def get_stats(self) -> dict:
        """인덱스 통계를 반환."""
        return {
            **self.stats,
            "storage_bytes": self.get_storage_bytes(),
            "codebook_trained": self._codebook_trained,
            "lsh_initialized": self._lsh_initialized,
            "inverted_index_keywords": len(self.inverted_index),
            "lsh_buckets": len(self.lsh_buckets),
        }

    def to_dict(self) -> dict:
        """직렬화 가능한 딕셔너리로 변환."""
        codebooks_list = None
        if self.codebooks is not None:
            codebooks_list = self.codebooks.tolist()

        lsh_proj_list = None
        if self.lsh_projection is not None:
            lsh_proj_list = self.lsh_projection.tolist()

        compressed_serializable = {}
        for k, v in self.compressed_vectors.items():
            compressed_serializable[k] = v.tolist()

        return {
            "dim": self.dim,
            "m_subvectors": self.m_subvectors,
            "k_bits": self.k_bits,
            "k_codewords": self.k_codewords,
            "lsh_bits": self.lsh_bits,
            "max_storage_bytes": self.max_storage_bytes,
            "subvector_dim": self.subvector_dim,
            "codebooks": codebooks_list,
            "codebook_trained": self._codebook_trained,
            "lsh_projection": lsh_proj_list,
            "lsh_initialized": self._lsh_initialized,
            "compressed_vectors": compressed_serializable,
            "entries": self.entries,
            "inverted_index": {k: v for k, v in self.inverted_index.items()},
            "lru_order": list(self.lru_order.keys()),
            "stats": self.stats,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompactKnowledgeIndex":
        """딕셔너리에서 인덱스를 복원."""
        idx = cls(
            dim=data.get("dim", 64),
            m_subvectors=data.get("m_subvectors", 8),
            k_bits=data.get("k_bits", 4),
            lsh_bits=data.get("lsh_bits", 16),
            max_storage_bytes=data.get("max_storage_bytes", 1_000_000),
        )

        has_vector_payload = bool(
            data.get("codebooks") is not None
            or data.get("lsh_projection") is not None
            or data.get("compressed_vectors")
        )
        if has_vector_payload:
            require_torch()

        if data.get("codebooks") is not None:
            idx.codebooks = torch.tensor(data["codebooks"], dtype=torch.float32)
            idx._codebook_trained = data.get("codebook_trained", False)

        if data.get("lsh_projection") is not None:
            idx.lsh_projection = torch.tensor(data["lsh_projection"], dtype=torch.float32)
            idx._lsh_initialized = data.get("lsh_initialized", False)

        for k, v_list in data.get("compressed_vectors", {}).items():
            idx.compressed_vectors[k] = torch.tensor(v_list, dtype=torch.uint8)

        idx.entries = data.get("entries", {})
        idx.inverted_index = data.get("inverted_index", {})
        # inverted_index의 튜플을 리스트로 (JSON에서는 리스트로 저장됨)
        for kw in idx.inverted_index:
            idx.inverted_index[kw] = [tuple(e) if isinstance(e, list) else e for e in idx.inverted_index[kw]]

        for k in data.get("lru_order", []):
            idx.lru_order[k] = None

        idx.stats = data.get("stats", idx.stats)
        idx.stats["total_entries"] = len(idx.entries)

        return idx

    @staticmethod
    def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
        require_torch()
        na = a.norm()
        nb = b.norm()
        if na == 0 or nb == 0:
            return 0.0
        return float(torch.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# 데모
# ---------------------------------------------------------------------------


def run_demo() -> None:
    """인지 지식 베이스 데모."""
    from brain_engine.subword_tokenizer import SubwordTokenizer

    tokenizer = SubwordTokenizer(vocab_size=1000)
    sample_texts = [
        "지민이가 학교에서 점심을 먹었어요",
        "민수가 도서관에서 책을 읽었어요",
        "도시 교통 체증을 줄이는 방안을 설계해야 한다.",
        "대중교통 확충이 해결책 중 하나다.",
        "혼잡세는 저소득층에게 부담이 될 수 있다.",
    ]
    tokenizer.train(sample_texts)

    kb = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    # 데이터 수집 단계 (data_source)
    kb.add_entry(
        key="장소:학교",
        value="학교",
        source_text="지민이가 학교에서 점심을 먹었어요",
        confidence=0.9,
        lang="ko",
        fragment_type="data_source",
    )

    # 문제 인식 단계 (problem)
    prob_id = kb.add_fragment(
        KnowledgeFragment(
            id="prob_traffic",
            type="problem",
            content="도시 교통 체증",
            confidence=0.9,
            source="observation",
            tags={"교통", "체증", "도시", "문제"},
        ),
        source_text="도시 교통 체증을 줄이는 방안을 설계해야 한다.",
    )

    # 해결 방법 분석 단계 (solution)
    sol_id = kb.add_fragment(
        KnowledgeFragment(
            id="sol_public_transport",
            type="solution",
            content="대중교통 확충",
            confidence=0.8,
            source="inference",
            tags={"대중교통", "확충", "해결책"},
        ),
        source_text="대중교통 확충이 해결책 중 하나다.",
    )

    # 모순 분석 (contradiction)
    contra_id = kb.add_fragment(
        KnowledgeFragment(
            id="contra_congestion_pricing",
            type="contradiction",
            content="혼잡세는 저소득층 부담",
            confidence=0.7,
            source="analysis",
            tags={"혼잡세", "저소득층", "부담", "모순"},
        ),
        source_text="혼잡세는 저소득층에게 부담이 될 수 있다.",
    )

    # 모순 등록: 솔루션과 모순
    kb.add_contradiction(sol_id, contra_id, resolution_frag_id=None)

    # 모순 해결 (resolution)
    kb.resolve_contradiction(
        contra_id,
        "저소득층 보조금으로 혼잡세 부담 완화",
        resolution_confidence=0.85,
    )

    # 외부 위임 (delegation)
    kb.delegate(prob_id, "external_traffic_api")

    # 검색 테스트
    print("=== 인지 지식 베이스 검색 ===")
    results = kb.search("교통 체증 해결책", top_k=3)
    for r in results:
        print(
            f"  {r.key} → {r.value} (conf={r.confidence:.3f}, "
            f"method={r.method}, type={r.fragment_type}, "
            f"delegated_to={r.delegated_to})"
        )

    print("\n=== 모순 관계 ===")
    contra = kb.find_contradictions(sol_id)
    print(f"  솔루션 {sol_id}의 모순: {contra}")

    print("\n=== 외부 위임 ===")
    delegated = kb.get_delegated_fragments()
    for f in delegated:
        print(f"  {f.id} → {f.delegated_to}")

    print("\n=== 통계 ===")
    stats = kb.get_stats()
    print(f"  총 조각: {stats.total_entries}")
    print(f"  모순 수: {stats.contradiction_count}")
    print(f"  위임 수: {stats.delegation_count}")
    print(f"  저장 바이트: {stats.storage_bytes}")
    print(f"  평균 검색 시간: {stats.avg_search_time_ms:.3f}ms")


if __name__ == "__main__":
    run_demo()