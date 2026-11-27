#!/usr/bin/env python3
"""
신뢰도 임계값 설정 모듈 - 후방 호환성 래퍼.

이 모듈은 brain_engine.confidence_module의 ConfidenceThresholdManager,
ConfidenceThreshold, ConfidenceAssessment을 재수출합니다.
신규 코드에서는 confidence_module을 직접 import하십시오.
"""

from brain_engine.confidence_module import (  # noqa: F401
    ConfidenceAssessment,
    ConfidenceThreshold,
    ConfidenceThresholdManager,
)

__all__ = ['ConfidenceThreshold', 'ConfidenceAssessment', 'ConfidenceThresholdManager']
