"""전역 작업공간(Global Workspace) 및 상황 바인딩 상태 관리.

NFR 설계의 "전역 작업공간" 개념을 적용.
모든 전문가는 이 작업공간을 통해 상태를 읽고 쓴다.
"""

from __future__ import annotations

from brain_engine.experts.base import ExpertContext
from brain_engine.unsupervised_evaluation_infrastructure import SituationBinding


class GlobalWorkspace:
    """상황 변수 바인딩의 전역 작업공간.

    SituationBinding을 래핑하며, 전문가 간 공유 컨텍스트를 제공한다.
    """

    def __init__(self, language: str, patterns: dict, stopwords: set[str] | None = None) -> None:
        self.language = language
        self.patterns = patterns
        self.stopwords = stopwords or set()
        self.binding = SituationBinding()

        # 전문가 간 공유 컨텍스트
        self.ctx = ExpertContext(language, patterns, self.binding, stopwords)

    def get_binding(self) -> SituationBinding:
        """최종 바인딩 결과를 반환한다."""
        return self.binding

    def get_context(self):
        """전문가 공유 컨텍스트를 반환한다."""
        return self.ctx
