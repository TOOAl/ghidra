"""
단위 테스트: RuleBasedExtractor (규칙 기반 추출기)

검증 항목:
  - config_loader 필수 주입 (None 시 ValueError)
  - 키워드/패턴을 설정 파일에서 로드
  - 엔티티 추출 (시간, 장소, 행위자, 목적, 수단, 조건, 결과)
  - 낱말 경계 검증 (오탐지 방지)
  - 파티클 기반 신뢰도 조정
  - 정적 검증 레이어 연동
  - 지원하지 않는 언어는 ValueError
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.extractor import RuleBasedExtractor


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
            "mutually_exclusive_pairs": [],
            "var_format_patterns": {
                "시간": ["오늘|내일|어제|오전|오후|저녁|자정|새벽"],
                "장소": ["학교|도서관|회사|시장|병원|카페|공원"],
                "행위자": ["선생님|의사|경찰|학생|아이|부모님|친구"],
                "수단": ["도보|택시|버스|기차|지하철|자전거|자동차"],
                "목적": ["공부|운동|휴식|치료|만남|여행"],
                "조건": ["만약|이면|는 경우|라면|명절|생일"],
                "결과": ["성공했다|포기했다|끝났다|실패했다|마쳤다"],
            },
            "negation_patterns": {"ko": ["아니|안 |않 |못 |없다"]},
            "hypothesis_patterns": {"ko": ["아마|아마도|아닐 수도|추정|가정|혹시"]},
        },
        "extractor": {
            "supported_languages": ["ko", "en"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {
                "keyword_with_particle": 0.90,
                "keyword_with_general_particle": 0.85,
                "keyword_single_word_boundary": 0.80,
                "phrase_keyword": 0.92,
                "phrase_keyword_location": 0.95,
                "regex_pattern": 0.75,
            },
            "lang_key_map": {
                "ko": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
                "en": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
            },
            "keywords": {
                "ko": {
                    "시간": ["오늘", "내일", "어제", "오전", "오후", "저녁", "자정", "새벽"],
                    "장소": ["학교", "도서관", "회사", "시장", "병원", "카페", "공원"],
                    "행위자": ["선생님", "의사", "경찰", "학생", "아이", "부모님", "친구"],
                    "목적": ["공부", "운동", "휴식", "치료", "만남", "여행"],
                    "수단": ["도보", "택시", "버스", "기차", "지하철", "자전거", "자동차"],
                    "조건": ["만약", "이면", "는 경우", "라면", "명절", "생일"],
                    "결과": ["성공했다", "포기했다", "끝났다", "실패했다", "마쳤다"],
                },
                "en": {
                    "시간": ["today", "tomorrow", "yesterday", "morning", "afternoon", "evening", "midnight"],
                    "장소": ["school", "library", "office", "market", "hospital", "cafe", "park"],
                    "행위자": ["teacher", "doctor", "police", "student", "child", "parent", "friend"],
                    "목적": ["study", "exercise", "rest", "treatment", "meeting", "travel"],
                    "수단": ["walk", "taxi", "bus", "train", "subway", "bicycle", "car"],
                    "조건": ["if", "holiday", "birthday", "anniversary"],
                    "결과": ["succeeded", "gave up", "finished", "failed", "completed"],
                },
            },
            "patterns": {
                "ko": {
                    "시간": ["오늘|내일|어제|오전|오후|저녁|자정|새벽"],
                    "장소": ["학교|도서관|회사|시장|병원|카페|공원"],
                    "행위자": ["선생님|의사|경찰|학생|아이|부모님|친구"],
                    "목적": ["공부|운동|휴식|치료|만남|여행"],
                    "수단": ["도보|택시|버스|기차|지하철|자전거|자동차"],
                    "조건": ["만약|이면|는 경우|라면|명절|생일"],
                    "결과": ["성공했다|포기했다|끝났다|실패했다|마쳤다"],
                },
                "en": {
                    "시간": ["today|tomorrow|yesterday|morning|afternoon|evening|midnight"],
                    "장소": ["school|library|office|market|hospital|cafe|park"],
                    "행위자": ["teacher|doctor|police|student|child|parent|friend"],
                    "목적": ["study|exercise|rest|treatment|meeting|travel"],
                    "수단": ["walk|taxi|bus|train|subway|bicycle|car"],
                    "조건": ["if|holiday|birthday|anniversary"],
                    "결과": ["succeeded|gave up|finished|failed|completed"],
                },
            },
            "particles": {
                "ko": {
                    "location": ["에서", "에", "로", "으로", "까지", "에서부터"],
                    "subject": ["가", "이", "은", "는"],
                    "object": ["을", "를"],
                    "instrument": ["로", "으로", "갖고", "써서"],
                },
                "en": {
                    "location": ["at", "in", "on", "to", "from"],
                    "subject": ["is", "are", "was", "were"],
                    "object": ["the", "a", "an"],
                    "instrument": ["with", "by", "using"],
                },
            },
            "phrase_keywords": {
                "ko": {
                    "장소": ["버스 정류장", "지하철 역", "대학교"],
                    "수단": ["대중교통", "사설 차량"],
                },
                "en": {
                    "장소": ["bus stop", "subway station"],
                    "수단": ["public transportation", "private car"],
                },
            },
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
    yield loader
    os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_extractor_requires_config_loader():
    """config_loader가 None이면 ValueError 발생."""
    with pytest.raises(ValueError, match="requires a config_loader"):
        RuleBasedExtractor(enable_static_verification=True, config_loader=None)


def test_extractor_instantiation(config_loader):
    """정상적인 인스턴스화."""
    extractor = RuleBasedExtractor(
        enable_static_verification=True, config_loader=config_loader
    )
    assert extractor.enable_static_verification is True
    assert extractor.config_loader is config_loader
    assert extractor.static_verifier is not None
    assert extractor._keywords == config_loader.get_dict("extractor", "keywords")
    assert extractor._patterns == config_loader.get_dict("extractor", "patterns")
    assert extractor._lang_particles == config_loader.get_dict("extractor", "particles")
    assert extractor._phrase_keywords == config_loader.get_dict("extractor", "phrase_keywords")


# ---------------------------------------------------------------------------
# 테스트: 추출
# ---------------------------------------------------------------------------


def test_extract_ko_basic(config_loader):
    """한국어 기본 추출 테스트."""
    extractor = RuleBasedExtractor(
        enable_static_verification=False, config_loader=config_loader
    )
    result = extractor.extract("오늘 학교에서 공부해요", lang="ko")

    assert "시간" in result
    assert "장소" in result
    assert "행위자" in result
    assert result["시간"][0] == "오늘"
    assert result["장소"][0] == "학교"
    assert result["시간"][1] > 0
    assert result["장소"][1] > 0


def test_extract_en_basic(config_loader):
    """영어 기본 추출 테스트."""
    extractor = RuleBasedExtractor(
        enable_static_verification=False, config_loader=config_loader
    )
    result = extractor.extract("I go to school today", lang="en")

    assert result["시간"][0] == "today"
    assert result["장소"][0] == "school"


def test_extract_unsupported_language(config_loader):
    """지원하지 않는 언어는 ValueError."""
    extractor = RuleBasedExtractor(config_loader=config_loader)
    with pytest.raises(ValueError, match="지원하지 않는 언어"):
        extractor.extract("test", lang="xx")


def test_extract_word_boundary(config_loader):
    """낱말 경계 위반 시 오탐지 방지."""
    extractor = RuleBasedExtractor(
        enable_static_verification=False, config_loader=config_loader
    )
    # "대학교에서 공부해요"에서 "대학교"는 구문 키워드로 정의됨.
    # "대학교"가 구문 키워드로 매칭되어야 하며, "학교"만 단독 매칭되면 안 됨.
    result = extractor.extract("대학교에서 공부해요", lang="ko")
    assert result["장소"][0] == "대학교", (
        f"구문 키워드 매칭 실패: '대학교에서'에서 '대학교'가 추출되지 않음: {result['장소'][0]}"
    )

    # 정상적인 경우: "학교에서 공부해요"에서 "학교"는 단독 단어이므로 매칭됨
    result2 = extractor.extract("학교에서 공부해요", lang="ko")
    assert result2["장소"][0] == "학교", (
        f"정상 매칭 실패: '학교에서'에서 '학교'가 추출되지 않음: {result2['장소'][0]}"
    )


def test_extract_word_boundary_english(config_loader):
    """영어 낱말 경계 위반 시 오탐지 방지."""
    extractor = RuleBasedExtractor(
        enable_static_verification=False, config_loader=config_loader
    )
    # "schoolhouse" 안에서 "school"은 경계 위반
    result = extractor.extract("I live in a schoolhouse", lang="en")
    assert result["장소"][0] is None, (
        f"경계 위반 오탐지: 'schoolhouse'에서 'school'이 추출됨: {result['장소'][0]}"
    )

    # 정상적인 경우: "I go to school"에서 "school"은 단독 단어
    result2 = extractor.extract("I go to school", lang="en")
    assert result2["장소"][0] == "school", (
        f"정상 매칭 실패: 'school'이 추출되지 않음: {result2['장소'][0]}"
    )


def test_extract_with_verification(config_loader):
    """정적 검증 레이어 적용 테스트."""
    extractor = RuleBasedExtractor(
        enable_static_verification=True, config_loader=config_loader
    )
    result = extractor.extract("오늘 학교에서 공부해요", lang="ko")

    assert result["시간"][0] == "오늘"
    assert result["장소"][0] == "학교"


# ---------------------------------------------------------------------------
# 테스트: 낱말 경계 검증
# ---------------------------------------------------------------------------


def test_has_word_boundary(config_loader):
    """_has_word_boundary 메서드 테스트."""
    extractor = RuleBasedExtractor(config_loader=config_loader)

    # 영어: 단어 경계 확인
    assert extractor._has_word_boundary("school", "school", 0, "en") is True
    assert extractor._has_word_boundary("schoolhouse", "school", 0, "en") is False
    assert extractor._has_word_boundary("my school", "school", 3, "en") is True

    # 한국어: CJK 문자 경계 확인
    assert extractor._has_word_boundary("학교", "학교", 0, "ko") is True
    assert extractor._has_word_boundary("대학교", "학교", 0, "ko") is False


def test_is_cjk_char(config_loader):
    """_is_cjk_char 정적 메서드 테스트."""
    assert RuleBasedExtractor._is_cjk_char("한", "ko") is True
    assert RuleBasedExtractor._is_cjk_char("校", "ko") is True
    assert RuleBasedExtractor._is_cjk_char("あ", "ja") is True
    assert RuleBasedExtractor._is_cjk_char("ア", "ja") is True
    assert RuleBasedExtractor._is_cjk_char("a", "en") is False  # 알파벳은 CJK 아님
    assert RuleBasedExtractor._is_cjk_char(" ", "en") is False  # 공백은 CJK 아님 (경계로 간주)
    assert RuleBasedExtractor._is_cjk_char(".", "en") is False  # 구두점도 CJK 아님


# ---------------------------------------------------------------------------
# 테스트: 신뢰도 계층
# ---------------------------------------------------------------------------


def test_confidence_tiers_from_config(config_loader):
    """신뢰도 계층이 설정 파일에서 로드됨."""
    extractor = RuleBasedExtractor(config_loader=config_loader)
    tiers = config_loader.get_dict("extractor", "default_confidence_tiers")
    assert extractor._conf_keyword_particle == tiers["keyword_with_particle"]
    assert extractor._conf_keyword_boundary == tiers["keyword_single_word_boundary"]
    assert extractor._conf_regex == tiers["regex_pattern"]