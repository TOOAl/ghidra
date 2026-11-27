#!/usr/bin/env python3
"""
신뢰도 보정 모듈 - 후방 호환성 래퍼.

이 모듈은 brain_engine.confidence_module의 PlattScaling,
HistogramBinning, calculate_ece, CalibrationResult, CalibrationReport,
get_platt_scaler, get_histogram_binning, reset_calibration을 재수출합니다.
신규 코드에서는 confidence_module을 직접 import하십시오.
"""

from brain_engine.confidence_module import (  # noqa: F401
    CalibrationReport,
    CalibrationResult,
    HistogramBinning,
    PlattScaling,
    calculate_ece,
    get_histogram_binning,
    get_platt_scaler,
    reset_calibration,
)

__all__ = [
    'PlattScaling',
    'HistogramBinning',
    'CalibrationResult',
    'CalibrationReport',
    'calculate_ece',
    'get_platt_scaler',
    'get_histogram_binning',
    'reset_calibration',
]
