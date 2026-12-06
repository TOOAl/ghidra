"""지식 베이스 관리자 모듈.

KnowledgeBaseManager: CognitiveKnowledgeBase와 CompactKnowledgeIndex를
선택적으로 사용할 수 있는 KB 관리자.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from brain_engine.quantized_knowledge_base import (
    CognitiveKnowledgeBase,
    CompactKnowledgeIndex,
)
from brain_engine.subword_tokenizer import SubwordTokenizer


class KnowledgeBaseManager:
    """지식 베이스 관리자.

    use_compact_index 플래그에 따라 기존 CognitiveKnowledgeBase 또는
    새로운 CompactKnowledgeIndex (PQ + LSH + 역색인)를 사용한다.
    """

    def __init__(
        self,
        tokenizer: Optional[SubwordTokenizer] = None,
        d_model: int = 64,
        enable_ternary: bool = True,
        encoder: Optional[nn.Module] = None,
        device: Optional[str] = None,
        use_compact_index: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.enable_ternary = enable_ternary
        self.encoder = encoder
        self.device = device
        self.use_compact_index = use_compact_index
        self.kb: Optional[CognitiveKnowledgeBase] = None
        self.compact_kb: Optional[CompactKnowledgeIndex] = None
        self._frag_source_texts: dict[str, str] = {}

    def create(self) -> CognitiveKnowledgeBase:
        """지식 베이스 인스턴스를 생성한다."""
        if self.tokenizer is None:
            raise ValueError("KB 생성을 위해 tokenizer가 필요합니다.")
        if self.use_compact_index:
            self.compact_kb = CompactKnowledgeIndex(
                dim=self.d_model,
                m_subvectors=8,
                k_bits=4,
                lsh_bits=16,
                max_storage_bytes=1_000_000,
            )
            self._frag_source_texts = {}
            return self.compact_kb
        else:
            self.kb = CognitiveKnowledgeBase(
                tokenizer=self.tokenizer,
                d_model=self.d_model,
                enable_ternary=self.enable_ternary,
            )
            self._frag_source_texts = {}
            return self.kb

    def populate(
        self,
        items: list[dict],
        var_names: list[str],
        encoder: Optional[nn.Module] = None,
    ) -> CognitiveKnowledgeBase:
        """아이템 리스트로 KB를 인구한다."""
        if self.kb is None and self.compact_kb is None:
            self.create()
        enc = encoder if encoder is not None else self.encoder
        if enc is None:
            raise ValueError("KB 인구를 위해 encoder가 필요합니다.")
        if self.device is None:
            device = next(enc.parameters()).device
        else:
            device = self.device

        if self.use_compact_index:
            assert self.compact_kb is not None
            # 1단계: 모든 항목 수집 + 텍스트 인코딩
            entries_to_add = []
            all_vectors = []
            for item in items:
                text = item.get("text", "")
                lang = item.get("language", "ko")
                variables = item.get("variables", {})
                for vn in var_names:
                    va = variables.get(vn, {})
                    value = va.get("value")
                    confidence = va.get("confidence", 0.8)
                    if value is not None:
                        key = f"{vn}:{value}"
                        ids = self.tokenizer.encode(text, add_special=True) if text else []
                        if len(ids) == 0:
                            vec = torch.zeros(self.d_model)
                        else:
                            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                            mask = (input_ids != 0).long()
                            enc.eval()
                            with torch.no_grad():
                                seq_output = enc(input_ids, mask, return_sequence=True)
                                vec = seq_output.mean(dim=1).squeeze(0).cpu()
                        entries_to_add.append(
                            {
                                "key": key,
                                "value": value,
                                "text": text,
                                "confidence": confidence,
                                "lang": lang,
                                "var_name": vn,
                                "vector": vec,
                            }
                        )
                        all_vectors.append(vec)
                        self._frag_source_texts[key] = text

            # 2단계: 코드북 학습
            if all_vectors:
                self.compact_kb.train_codebook(all_vectors)

            # 3단계: 모든 항목 추가
            for entry in entries_to_add:
                self.compact_kb.add(
                    key=entry["key"],
                    value=entry["value"],
                    vector=entry["vector"],
                    confidence=entry["confidence"],
                    source_text=entry["text"],
                    keywords=[entry["key"], entry["var_name"], entry["lang"]],
                )
            self.compact_kb.stats["total_entries"] = len(self.compact_kb.entries)
            self.compact_kb._update_storage_stats()
            print(f"  지식 베이스 항목: {len(self.compact_kb.entries)}개 (CompactKnowledgeIndex)")
            print(f"  벡터 인덱스: {len(self.compact_kb.compressed_vectors)}개 (PQ 압축)")
            return self.compact_kb
        else:
            assert self.kb is not None
            self._frag_source_texts = {}
            for item in items:
                text = item.get("text", "")
                lang = item.get("language", "ko")
                variables = item.get("variables", {})
                for vn in var_names:
                    va = variables.get(vn, {})
                    value = va.get("value")
                    confidence = va.get("confidence", 0.8)
                    if value is not None:
                        key = f"{vn}:{value}"
                        frag_id = self.kb.add_entry(
                            key=key,
                            value=value,
                            source_text=text,
                            confidence=confidence,
                            lang=lang,
                            var_name=vn,
                        )
                        self._frag_source_texts[frag_id] = text
            enc.eval()
            with torch.no_grad():
                for frag_id, source_text in self._frag_source_texts.items():
                    if not source_text:
                        continue
                    ids = self.tokenizer.encode(source_text, add_special=True)
                    if len(ids) == 0:
                        continue
                    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                    mask = (input_ids != 0).long()
                    seq_output = enc(input_ids, mask, return_sequence=True)
                    sentence_embedding = seq_output.mean(dim=1).squeeze(0)
                    self.kb.vector_index.add(frag_id, sentence_embedding)
            self.kb._update_stats()
            print(f"  지식 베이스 항목: {self.kb.stats.total_entries}개")
            print(f"  벡터 인덱스: {self.kb.stats.vector_index_size}개 (신경망 임베딩 연동)")
            return self.kb

    def search(
        self,
        query_text: str,
        var_name: Optional[str] = None,
        top_k: int = 5,
        min_confidence: float = 0.3,
    ):
        """쿼리 텍스트로 KB를 검색한다."""
        if self.use_compact_index:
            if self.compact_kb is None or not self.compact_kb.entries:
                return []
            if self.encoder is None or self.tokenizer is None:
                return []
            ids = self.tokenizer.encode(query_text, add_special=True)
            if len(ids) == 0:
                return []
            device = self.device
            if device is None and self.encoder is not None:
                device = next(self.encoder.parameters()).device
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = (input_ids != 0).long()
            self.encoder.eval()
            with torch.no_grad():
                seq_output = self.encoder(input_ids, mask, return_sequence=True)
                query_vec = seq_output.mean(dim=1).squeeze(0)
            results = self.compact_kb.search(
                query_vec, top_k=top_k, min_similarity=min_confidence, use_lsh=False
            )
            if var_name is not None:
                prefix = f"{var_name}:"
                results = [(k, s) for k, s in results if k.startswith(prefix)]
            output = []
            for key, sim in results:
                entry = self.compact_kb.entries.get(key)
                if entry:
                    output.append((entry["value"], sim, entry.get("source_text", "")))
            return output
        else:
            if self.kb is None:
                return []
            return self.kb.search(
                query_text=query_text,
                var_name=var_name,
                top_k=top_k,
                min_confidence=min_confidence,
            )

    def add_entry(
        self,
        key: str,
        value: str,
        source_text: str,
        confidence: float = 0.8,
        lang: str = "ko",
        var_name: Optional[str] = None,
    ) -> str:
        """단일 항목을 KB에 추가한다."""
        if self.use_compact_index:
            if self.compact_kb is None:
                self.create()
            assert self.compact_kb is not None
            if self.encoder is not None and self.tokenizer is not None:
                ids = self.tokenizer.encode(source_text, add_special=True)
                if len(ids) > 0:
                    device = self.device
                    if device is None:
                        device = next(self.encoder.parameters()).device
                    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                    mask = (input_ids != 0).long()
                    self.encoder.eval()
                    with torch.no_grad():
                        seq_output = self.encoder(input_ids, mask, return_sequence=True)
                        vec = seq_output.mean(dim=1).squeeze(0).cpu()
                else:
                    vec = torch.zeros(self.d_model)
            else:
                vec = torch.zeros(self.d_model)
            self.compact_kb.add(
                key=key,
                value=value,
                vector=vec,
                confidence=confidence,
                source_text=source_text,
                keywords=[key, var_name or "", lang],
            )
            self._frag_source_texts[key] = source_text
            return key
        else:
            if self.kb is None:
                self.create()
            assert self.kb is not None
            frag_id = self.kb.add_entry(
                key=key,
                value=value,
                source_text=source_text,
                confidence=confidence,
                lang=lang,
                var_name=var_name,
            )
            self._frag_source_texts[frag_id] = source_text
            return frag_id

    def update_embedding(
        self,
        frag_id: str,
        encoder: Optional[nn.Module] = None,
    ) -> None:
        """특정 항목의 임베딩을 업데이트한다."""
        if self.use_compact_index:
            if self.compact_kb is None or frag_id not in self._frag_source_texts:
                return
            enc = encoder if encoder is not None else self.encoder
            if enc is None:
                return
            source_text = self._frag_source_texts[frag_id]
            if not source_text:
                return
            device = self.device
            ids = self.tokenizer.encode(source_text, add_special=True)
            if len(ids) == 0:
                return
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = (input_ids != 0).long()
            enc.eval()
            with torch.no_grad():
                seq_output = enc(input_ids, mask, return_sequence=True)
                sentence_embedding = seq_output.mean(dim=1).squeeze(0).cpu()
            entry = self.compact_kb.entries.get(frag_id)
            if entry:
                self.compact_kb.add(
                    key=frag_id,
                    value=entry["value"],
                    vector=sentence_embedding,
                    confidence=entry.get("confidence", 0.8),
                    source_text=source_text,
                    keywords=[frag_id, entry.get("var_name", ""), entry.get("lang", "ko")],
                )
        else:
            if self.kb is None:
                return
            enc = encoder if encoder is not None else self.encoder
            if enc is None or frag_id not in self._frag_source_texts:
                return
            source_text = self._frag_source_texts[frag_id]
            if not source_text:
                return
            device = self.device
            ids = self.tokenizer.encode(source_text, add_special=True)
            if len(ids) == 0:
                return
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = (input_ids != 0).long()
            enc.eval()
            with torch.no_grad():
                seq_output = enc(input_ids, mask, return_sequence=True)
                sentence_embedding = seq_output.mean(dim=1).squeeze(0)
            self.kb.vector_index.add(frag_id, sentence_embedding)
            self.kb._update_stats()

    def lookup(
        self,
        text: Optional[str],
        lang: str,
        var_name: str,
        kb_conf_thresh: Optional[float] = None,
    ) -> tuple[Optional[str], float, bool]:
        """지식 베이스에서 항목을 조회한다."""
        if text is None:
            return None, 0.0, False
        if kb_conf_thresh is None:
            kb_conf_thresh = 0.3
        kb = self.compact_kb if self.use_compact_index else self.kb
        if kb is None:
            return None, 0.0, False
        if self.use_compact_index:
            if not kb.entries:
                return None, 0.0, False
            if self.encoder is None or self.tokenizer is None:
                return None, 0.0, False
            ids = self.tokenizer.encode(text, add_special=True)
            if len(ids) == 0:
                return None, 0.0, False
            device = self.device
            if device is None and self.encoder is not None:
                device = next(self.encoder.parameters()).device
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = (input_ids != 0).long()
            self.encoder.eval()
            with torch.no_grad():
                seq_output = self.encoder(input_ids, mask, return_sequence=True)
                query_vec = seq_output.mean(dim=1).squeeze(0)
            results = kb.search(query_vec, top_k=1, min_similarity=kb_conf_thresh, use_lsh=False)
            if var_name is not None:
                prefix = f"{var_name}:"
                results = [(k, s) for k, s in results if k.startswith(prefix)]
            if results:
                key, sim = results[0]
                entry = kb.entries.get(key)
                if entry:
                    return entry["value"], sim, True
            return None, 0.0, False
        else:
            kb_results = kb.search(
                query_text=text,
                var_name=var_name,
                top_k=1,
                min_confidence=kb_conf_thresh,
            )
            if kb_results and kb_results[0].confidence >= kb_conf_thresh:
                return kb_results[0].value, kb_results[0].confidence, True
            return None, 0.0, False

    def to_dict(self) -> Optional[dict]:
        """KB 상태를 직렬화 가능한 딕셔너리로 반환한다."""
        if self.use_compact_index:
            if self.compact_kb is None:
                return None
            return {
                "use_compact_index": True,
                "compact_kb_stats": self.compact_kb.get_stats(),
                "entries": {
                    k: {
                        "value": v["value"],
                        "confidence": v["confidence"],
                        "source_text": v.get("source_text", ""),
                    }
                    for k, v in self.compact_kb.entries.items()
                },
            }
        else:
            if self.kb is None:
                return None
            return self.kb.to_dict()

    def from_dict(self, data: dict) -> None:
        """직렬화된 상태에서 KB를 복원한다."""
        if data.get("use_compact_index"):
            if self.tokenizer is None:
                raise ValueError("KB 복원을 위해 tokenizer가 필요합니다.")
            self.use_compact_index = True
            self.compact_kb = CompactKnowledgeIndex(
                dim=self.d_model,
                m_subvectors=8,
                k_bits=4,
                lsh_bits=16,
                max_storage_bytes=1_000_000,
            )
            enc = self.encoder
            if enc is None:
                raise ValueError("CompactKnowledgeIndex 복원을 위해 encoder가 필요합니다.")
            device = self.device
            if device is None:
                device = next(enc.parameters()).device
            entries = data.get("entries", {})
            vectors = []
            keys = []
            values = []
            confidences = []
            source_texts = []
            keywords_lists = []
            for key, entry_data in entries.items():
                source_text = entry_data.get("source_text", "")
                ids = self.tokenizer.encode(source_text, add_special=True) if source_text else []
                if len(ids) == 0:
                    vec = torch.zeros(self.d_model)
                else:
                    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                    mask = (input_ids != 0).long()
                    enc.eval()
                    with torch.no_grad():
                        seq_output = enc(input_ids, mask, return_sequence=True)
                        vec = seq_output.mean(dim=1).squeeze(0).cpu()
                vectors.append(vec)
                keys.append(key)
                values.append(entry_data["value"])
                confidences.append(entry_data.get("confidence", 0.8))
                source_texts.append(source_text)
                keywords_lists.append([key])
            if vectors:
                self.compact_kb.train_codebook(vectors)
                for k, v, vec, c, st, kw in zip(
                    keys, values, vectors, confidences, source_texts, keywords_lists
                ):
                    self.compact_kb.add(
                        key=k, value=v, vector=vec,
                        confidence=c, source_text=st, keywords=kw,
                    )
            self._frag_source_texts = {
                k: entry_data.get("source_text", "") for k, entry_data in entries.items()
            }
        else:
            from brain_engine.quantized_knowledge_base import CognitiveKnowledgeBase

            if self.tokenizer is None:
                raise ValueError("KB 복원을 위해 tokenizer가 필요합니다.")
            self.kb = CognitiveKnowledgeBase.from_dict(data, self.tokenizer)

    def get_stats(self) -> dict:
        """KB 통계를 반환한다."""
        if self.use_compact_index:
            if self.compact_kb is None:
                return {
                    "total_entries": 0,
                    "vector_index_size": 0,
                    "use_compact_index": True,
                }
            stats = self.compact_kb.get_stats()
            stats["use_compact_index"] = True
            return stats
        else:
            if self.kb is None:
                return {"total_entries": 0, "vector_index_size": 0}
            return {
                "total_entries": self.kb.stats.total_entries,
                "vector_index_size": self.kb.stats.vector_index_size,
                "storage_bytes": self.kb.stats.storage_bytes,
                "contradiction_count": self.kb.stats.contradiction_count,
                "delegation_count": self.kb.stats.delegation_count,
                "use_compact_index": False,
            }

    @property
    def is_empty(self) -> bool:
        if self.use_compact_index:
            return self.compact_kb is None or len(self.compact_kb.entries) == 0
        return self.kb is None or self.kb.stats.total_entries == 0
