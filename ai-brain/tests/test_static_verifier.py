"""
단위 테스트: StaticVerificationLayer (정적 분석 검증 레이어)

검증 항목:
  - ConfigLoader 필수 주입 (None 시 ValueError)
  - 형식 검증: 변수별 허용 패턴 일치 여부
  - 부정 탐지: 부정 표현 주변 신뢰도 하락
  - 가정 탐지: 가정 표현 주변 신뢰도 하락
  - 교차 변수 일관성: 같은 값이 두 변수에 추출되면 신뢰도 하향
  - 임계값 검증: 조정된 신뢰도가 임계값 미만이면 무효화
  - 통계: pass/fail/adjustment rate
  - verify_extraction 편의 함수: verifier 필수
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.static_verifier import (
    StaticVerificationLayer,
    verify_extraction,
    VerificationResult,
)


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def config_loader():
    """테스트용 ConfigLoader 인스턴스."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000, "d_model": 64, "n_heads": 4, "n_layers": 2,
            "d_ff": 256, "max_len": 128, "dropout": 0.1, "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3, "bio_loss_weight": 0.5, "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3, "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45, "entity_threshold": 0.5,
            "abstract_threshold": 0.5, "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75, "centroid_sim_threshold": 0.3,
            "use_compact_index": False,
        },
        "static_verifier": {
            "enabled": True,
            "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3,
            "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4,
            "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [["장소", "행위자"], ["시간", "장소"], ["수단", "행위자"]],
            "var_format_patterns": {
                "시간": ["오늘|내일|어제|오전|오후|저녁|자정|새벽"],
                "장소": ["학교|도서관|회사|시장|병원|카페|공원"],
                "행위자": ["선생님|의사|경찰|학생|아이|부모님|친구"],
                "수단": ["도보|택시|버스|기차|지하철|자전거|자동차"],
                "목적": ["공부|운동|휴식|치료|만남|여행"],
                "조건": ["만약|이면|는 경우|라면|명절|생일"],
                "결과": ["성공했다|포기했다|끝났다|실패했다|마쳤다"],
            },
            "negation_patterns": {
                "ko": ["아니|안 |않 |못 |없다"],
                "en": ["\\bnot\\b|\\bnever\\b|\\bnone\\b"],
            },
            "hypothesis_patterns": {
                "ko": ["아마|아마도|아닐 수도|추정|가정|혹시"],
                "en": ["\\bmaybe\\b|\\bperhaps\\b|\\bpossibly\\b"],
            },
        },
        "extractor": {
            "supported_languages": ["ko", "en"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0, "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0, "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True, "enable_verifier_improvement": True,
            "enable_memory_consolidation": True, "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05, "strengthen_factor": 1.1, "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000, "curiosity_threshold": 0.6,
            "novelty_weight": 0.4, "uncertainty_weight": 0.4, "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7, "default_fatigue": 0.3, "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {}, "inference_failure": {},
            "idle_rest": {}, "background_training": {},
            "inference_bonus": {}, "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    loader = ConfigLoader(config_path=path, auto_reload=False)
    loader.config_data = config  # 테스트 전용: 설정 딕셔너리 노출
    yield loader
    os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_verifier_requires_config_loader():
    """config_loader가 None이면 ValueError 발생."""
    with pytest.raises(ValueError, match="requires a config_loader"):
        StaticVerificationLayer(enabled=True, config_loader=None)


def test_verifier_instantiation(config_loader):
    """정상적인 인스턴스화."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier.enabled is True
    assert verifier.min_confidence_threshold == 0.3
    assert verifier.negation_penalty == 0.3
    assert verifier.hypothesis_penalty == 0.5
    assert verifier.format_mismatch_penalty == 0.4
    assert verifier.cross_variable_penalty == 0.5


# ---------------------------------------------------------------------------
# 테스트: 형식 검증
# ---------------------------------------------------------------------------


def test_check_format_valid(config_loader):
    """허용 패턴과 일치하는 값은 True."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._check_format("오늘", "시간") is True
    assert verifier._check_format("학교", "장소") is True
    assert verifier._check_format("선생님", "행위자") is True


def test_check_format_invalid(config_loader):
    """허용 패턴과 일치하지 않는 값은 False."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._check_format("unknown_word", "시간") is False
    assert verifier._check_format("unknown_word", "장소") is False


def test_check_format_no_pattern_defined(config_loader):
    """패턴이 정의되지 않은 변수는 통과."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._check_format("any_value", "undefined_var") is True


# ---------------------------------------------------------------------------
# 테스트: 부정/가정 탐지
# ---------------------------------------------------------------------------


def test_detect_negation_ko(config_loader):
    """한국어 부정 표현 탐지."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._detect_negation("아니 오늘 학교에", "ko", "오늘") is True
    assert verifier._detect_negation("오늘 학교에 안 가요", "ko", "학교") is True
    assert verifier._detect_negation("오늘 학교에 가요", "ko", "학교") is False


def test_detect_negation_en(config_loader):
    """영어 부정 표현 탐지."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._detect_negation("not today at school", "en", "today") is True
    assert verifier._detect_negation("today at school", "en", "today") is False


def test_detect_hypothesis_ko(config_loader):
    """한국어 가정 표현 탐지."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    assert verifier._detect_hypothesis("아마 오늘 학교에", "ko", "오늘") is True
    assert verifier._detect_hypothesis("오늘 학교에 가요", "ko", "오늘") is False


# ---------------------------------------------------------------------------
# 테스트: verify (통합)
# ---------------------------------------------------------------------------


def test_verify_valid_extraction(config_loader):
    """유효한 추출 결과는 통과."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    results = verifier.verify(
        {"시간": ("오늘", 0.8), "장소": ("학교", 0.9)},
        "오늘 학교에서 공부해요",
        lang="ko",
    )
    assert results["시간"].is_valid is True
    assert results["장소"].is_valid is True
    assert results["시간"].value == "오늘"
    assert results["장소"].value == "학교"


def test_verify_format_mismatch(config_loader):
    """형식 불일치 시 신뢰도 하향."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    results = verifier.verify(
        {"시간": ("unknown_word", 0.8)},
        "unknown_word",
        lang="ko",
    )
    assert results["시간"].is_valid is False
    assert results["시간"].verified_confidence < results["시간"].original_confidence


def test_verify_negation(config_loader):
    """부정 표현 시 신뢰도 하향 및 무효화."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    results = verifier.verify(
        {"장소": ("학교", 0.9)},
        "학교에 안 가요",
        lang="ko",
    )
    assert results["장소"].is_valid is False
    assert results["장소"].verified_confidence < 0.3  # 0.9 * 0.3 = 0.27 < 0.3


def test_verify_cross_variable_consistency(config_loader):
    """같은 값이 두 변수에 추출되면 둘 다 신뢰도 하향."""
    # var_format_patterns를 .*로 설정해 모든 값이 형식 검증을 통과하도록
    config = dict(config_loader.config_data)
    config["static_verifier"]["var_format_patterns"] = {
        "장소": [".*"],
        "행위자": [".*"],
    }
    import tempfile, json, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        cross_loader = ConfigLoader(config_path=path, auto_reload=False)
        verifier = StaticVerificationLayer(enabled=True, config_loader=cross_loader)
        results = verifier.verify(
            {"장소": ("학교", 0.9), "행위자": ("학교", 0.9)},
            "학교",
            lang="ko",
        )
        # 상호 배타성 쌍 (장소, 행위자)에 동일한 값 -> 페널티 적용
        assert results["장소"].verified_confidence < 0.9
        assert results["행위자"].verified_confidence < 0.9
    finally:
        os.unlink(path)


def test_verify_disabled(config_loader):
    """검증 레이어 비활성화 시 모든 항목 통과."""
    verifier = StaticVerificationLayer(enabled=False, config_loader=config_loader)
    results = verifier.verify(
        {"시간": ("unknown", 0.1)},
        "unknown",
        lang="ko",
    )
    assert results["시간"].is_valid is True
    assert results["시간"].verified_confidence == 0.1


# ---------------------------------------------------------------------------
# 테스트: verify_extraction 편의 함수
# ---------------------------------------------------------------------------


def test_verify_extraction_requires_verifier(config_loader):
    """verifier가 None이면 ValueError 발생."""
    with pytest.raises(ValueError, match="requires a StaticVerificationLayer"):
        verify_extraction(
            {"시간": ("오늘", 0.8)},
            "오늘 학교에서",
            lang="ko",
            verifier=None,
        )


def test_verify_extraction_with_verifier(config_loader):
    """정상적인 verifier로 검증."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    result = verify_extraction(
        {"시간": ("오늘", 0.8), "장소": ("학교", 0.9)},
        "오늘 학교에서 공부해요",
        lang="ko",
        verifier=verifier,
    )
    assert result["시간"] == ("오늘", 0.8)
    assert result["장소"] == ("학교", 0.9)


# ---------------------------------------------------------------------------
# 테스트: 통계
# ---------------------------------------------------------------------------


def test_stats(config_loader):
    """검증 통계 정확성."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    verifier.verify({"시간": ("오늘", 0.8)}, "오늘 학교에서", lang="ko")
    verifier.verify({"장소": ("unknown", 0.8)}, "unknown", lang="ko")

    stats = verifier.get_stats()
    assert stats["total_verified"] == 2
    assert stats["passed"] == 1
    assert stats["failed"] == 1
    assert 0.0 <= stats["pass_rate"] <= 1.0
    assert 0.0 <= stats["fail_rate"] <= 1.0


def test_reset_stats(config_loader):
    """통계 초기화."""
    verifier = StaticVerificationLayer(enabled=True, config_loader=config_loader)
    verifier.verify({"시간": ("오늘", 0.8)}, "오늘 학교에서", lang="ko")
    verifier.reset_stats()
    stats = verifier.get_stats()
    assert stats["total_verified"] == 0
    assert stats["passed"] == 0
    assert stats["failed"] == 0