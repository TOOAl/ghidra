"""전문가 오케스트레이터.

NFR 설계의 "시상형 라우터"와 "전역 작업공간" 개념을 적용.
여러 전문가를 순서대로 실행하여 상황 변수를 추출한다.
"""

from __future__ import annotations

from typing import Optional

from brain_engine.experts import EXPERT_ORDER, EXPERT_REGISTRY, VariableExpert
from brain_engine.experts.base import ExpertContext
from brain_engine.workspace import GlobalWorkspace


class ExpertOrchestrator:
    """전문가들을 조율하여 상황 변수 바인딩을 수행한다.

    전문가들은 등록된 순서(행위자 → 장소 → 수단 → 시간 → 조건 → 결과 → 목적)
   대로 실행되며, 전역 작업공간을 통해 상태를 공유한다.
    """

    def __init__(self, language: str, patterns: dict, stopwords: set[str] | None = None) -> None:
        self.language = language
        self.patterns = patterns
        self.stopwords = stopwords or set()
        self.workspace = GlobalWorkspace(language, patterns, stopwords)
        self.ctx = self.workspace.get_context()

        # 언어별 전문가 인스턴스 생성
        self.experts: list[VariableExpert] = []
        self._build_experts()

    def _build_experts(self) -> None:
        """등록된 전문가들을 인스턴스화한다."""
        for var_type in EXPERT_ORDER:
            expert_cls = EXPERT_REGISTRY.get(var_type)
            if expert_cls is None:
                continue
            try:
                expert = expert_cls(self.ctx)
                self.experts.append(expert)
            except Exception:
                # 전문가 생성 실패는 개별 전문가 문제로 간주하고 스킵
                pass

    def bind(self, text: str):
        """텍스트로부터 상황 변수 바인딩을 수행한다.

        전문가들을 순서대로 실행하여 각 변수를 추출한다.
        """
        if not text or not text.strip():
            return self.workspace.get_binding()

        for expert in self.experts:
            try:
                expert.extract(text)
            except Exception:
                # 개별 전문가 실패는 전체를 중단시키지 않음
                continue

        return self.workspace.get_binding()

    def get_expert(self, variable_type: str) -> Optional[VariableExpert]:
        """특정 변수 타입의 전문가를 반환한다."""
        for expert in self.experts:
            if expert.VARIABLE_TYPE == variable_type:
                return expert
        return None
