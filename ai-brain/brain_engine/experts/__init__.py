"""상황 변수 추출 전문가 모듈 패키지.

NFR(NeuroFlow Reasoner) 설계의 "피질형 전문가 회로(Cortical Experts)" 개념을 적용.
각 전문가는 하나의 상황 변수(행위자, 장소, 수단, 시간, 조건, 결과, 목적)를
독립적으로 추출하며, 전역 작업공간(Global Workspace)을 통해 상태를 공유한다.
"""

from .base import VariableExpert, ExpertContext
from .agent import AgentExpert
from .place import PlaceExpert
from .means import MeansExpert
from .time import TimeExpert
from .condition import ConditionExpert
from .result import ResultExpert
from .purpose import PurposeExpert

__all__ = [
    'VariableExpert',
    'ExpertContext',
    'AgentExpert',
    'PlaceExpert',
    'MeansExpert',
    'TimeExpert',
    'ConditionExpert',
    'ResultExpert',
    'PurposeExpert',
]

# 전문가 등록 순서 (섹션 1~7 순서 유지)
EXPERT_REGISTRY: dict[str, type[VariableExpert]] = {
    '행위자': AgentExpert,
    '장소': PlaceExpert,
    '수단': MeansExpert,
    '시간': TimeExpert,
    '조건': ConditionExpert,
    '결과': ResultExpert,
    '목적': PurposeExpert,
}

EXPERT_ORDER: list[str] = ['행위자', '장소', '수단', '시간', '조건', '결과', '목적']
