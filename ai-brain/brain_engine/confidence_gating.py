#!/usr/bin/env python3
"""
신뢰도 게이팅 모듈 (Confidence Gating Module) - 후방 호환성 래퍼.

이 모듈은 brain_engine.confidence_module의 ConfidenceGating을 재수출합니다.
신규 코드에서는 confidence_module을 직접 import하십시오.
"""

from brain_engine.confidence_module import ConfidenceGating  # noqa: F401

__all__ = ['ConfidenceGating']
