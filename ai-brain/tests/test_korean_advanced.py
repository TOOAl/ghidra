#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
통합 테스트: 모델 헤드 확장 / 엔티티 타입 매핑 / Platt 신뢰도 보정 / 하이브리드 전략

검증 항목:
  - NLI 분류 헤드 출력 형태 (batch, nli_classes)
  - QA span 추출 헤드 출력 형태 (batch, seq_len, 2)
  - forward 결과에 nli_logits / qa_span_logits 포함
  - Platt 스케일링 보정기 학습 및 보정 (raw conf → calibrated conf)
  - expected_calibration_error (ECE) 범위 및 완벽 보정 시 0
  - KLUE-NER 7개 타입 → 우리 연구 7개 변수 매핑 테이블
  - 하이브리드 전략: 모순 탐지 규칙 우선 / 유사도 신경망 우선 / QA 규칙 우선
  - 미니 엔드투엔드 평가 (KorNLI/KorSTS/KLUE NER) 수행 및 결과 필드 검증
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch

from brain_engine.calibration import expected_calibration_error
from brain_engine.config_loader import ConfigLoader
from brain_engine.hybrid_strategy import HybridStrategy
from brain_engine.klue_schema_mapping import (
    KLUE_NER_TYPES,
    MODEL_VAR_TO_KLUE_NER_TYPES,
    KLUENERMapper,
    MappedKLUENEREntity,
    map_klue_ner_type,
)
from brain_engine.logical_reasoner import LogicalReasoner
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from tests.evaluation.korean_benchmark import KoreanBenchmarkHarness

# ---------------------------------------------------------------------------
# 픽스처 (tests/test_model.py와 동일 구조)
# ---------------------------------------------------------------------------


@pytest.fixture
def config_loader():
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
            "enabled": True, "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3, "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4, "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [],
            "var_format_patterns": {},
            "negation_patterns": {},
            "hypothesis_patterns": {},
        },
        "extractor": {
            "supported_languages": ["ko", "en"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {
                "ko": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
                "en": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
            },
            "keywords": {
                "ko": {"시간": ["오늘", "내일"], "장소": ["학교", "도서관"],
                       "행위자": ["학생", "선생님"], "목적": ["공부", "운동"],
                       "수단": ["도보", "버스"], "조건": ["만약", "라면"],
                       "결과": ["성공했다", "끝났다"]},
                "en": {"시간": ["today", "tomorrow"], "장소": ["school", "library"],
                       "행위자": ["student", "teacher"], "목적": ["study", "exercise"],
                       "수단": ["walk", "bus"], "조건": ["if", "when"],
                       "결과": ["succeeded", "finished"]},
            },
            "patterns": {
                "ko": {"시간": ["오늘|내일"], "장소": ["학교|도서관"],
                       "행위자": ["학생|선생님"], "목적": ["공부|운동"],
                       "수단": ["도보|버스"], "조건": ["만약|라면"],
                       "결과": ["성공했다|끝났다"]},
                "en": {"시간": ["today|tomorrow"], "장소": ["school|library"],
                       "행위자": ["student|teacher"], "목적": ["study|exercise"],
                       "수단": ["walk|bus"], "조건": ["if|when"],
                       "결과": ["succeeded|finished"]},
            },
            "particles": {
                "ko": {"location": ["에서", "에"], "subject": ["가", "이"],
                       "object": ["을", "를"], "instrument": ["로", "으로"]},
                "en": {"location": ["at", "in", "on"], "subject": ["is", "are"],
                       "object": ["the", "a"], "instrument": ["with", "by"]},
            },
            "phrase_keywords": {
                "ko": {"장소": ["버스 정류장"], "수단": ["대중교통"]},
                "en": {"장소": ["bus stop"], "수단": ["public transportation"]},
            },
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    loader = ConfigLoader(config_path=path, auto_reload=False)
    yield loader
    os.unlink(path)


# ---------------------------------------------------------------------------
# 모델 헤드 확장
# ---------------------------------------------------------------------------


def test_forward_includes_nli_and_qa_span_logits(config_loader):
    """forward 결과에 nli_logits, qa_span_logits가 포함된다."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    model.eval()

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "nli_logits" in output
    assert "qa_span_logits" in output
    assert output["nli_logits"].shape == (1, config.nli_classes)  # (batch, 3)
    assert output["qa_span_logits"].shape == (1, 5, 2)  # (batch, seq, 2)


def test_nli_head_labels(config_loader):
    """NLI 헤드 라벨은 entailment/contradiction/neutral 3개이다."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    assert model.nli_labels == ["entailment", "contradiction", "neutral"]
    assert config.nli_classes == 3


# ---------------------------------------------------------------------------
# Platt 신뢰도 보정
# ---------------------------------------------------------------------------


def test_platt_calibrator_learns_direction():
    """보정기 학습 후 고신뢰/저신뢰 샘플의 보정값 방향이 정확도와 일치한다."""
    from brain_engine.calibration import RuleConfidenceCalibrator

    calibrator = RuleConfidenceCalibrator(method="platt")
    # 고신표 샘플은 모두 정답, 저신표 샘플은 모두 오답 (완벽 반비례)
    raw = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]
    acc = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    calibrator.fit(raw, acc)
    assert calibrator._trained is True
    high = calibrator.calibrate(0.9)
    low = calibrator.calibrate(0.1)
    assert high > low  # 학습 전에는 0.9 > 0.1 이었는데도 방향이 학습에 따라 재조정됨
    assert 0.0 <= high <= 1.0 and 0.0 <= low <= 1.0


def test_model_fit_and_calibrate_nli(config_loader):
    """모델의 fit_nli_calibrator / calibrate_nli_confidence가 동작한다."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    raw = [0.8, 0.8, 0.2, 0.2]
    acc = [1.0, 1.0, 0.0, 0.0]
    model.fit_nli_calibrator(raw, acc)
    high = model.calibrate_nli_confidence(0.8)
    low = model.calibrate_nli_confidence(0.2)
    assert high > low


def test_expected_calibration_error_bounds():
    """ECE는 [0, 1] 범위이며, 완벽 보정 시 0이다."""
    confs = [0.1, 0.5, 0.9]
    accs = [0.0, 1.0, 1.0]
    ece = expected_calibration_error(confs, accs)
    assert 0.0 <= ece <= 1.0

    # 완벽 보정: 신뢰도 == 정확도
    assert expected_calibration_error([0.0, 1.0], [0.0, 1.0]) == 0.0
    assert expected_calibration_error([0.7, 0.7, 0.7], [1.0, 1.0, 1.0]) > 0.0
    assert expected_calibration_error([], []) == 0.0


def test_model_extra_state_preserves_nli_calibrator(config_loader):
    """get_extra_state/load_extra_state로 Platt 보정기 상태를 복원할 수 있다."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    model.fit_nli_calibrator([0.9, 0.9, 0.1, 0.1], [1.0, 1.0, 0.0, 0.0])
    extra_state = model.get_extra_state()
    assert "nli_calibrator" in extra_state
    assert extra_state["nli_calibrator"]["trained"] is True

    model2 = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    model2.load_extra_state(extra_state)
    assert model2.calibrate_nli_confidence(0.9) == model.calibrate_nli_confidence(0.9)
    assert model2.calibrate_nli_confidence(0.1) == model.calibrate_nli_confidence(0.1)


# ---------------------------------------------------------------------------
# KLUE-NER 엔티티 타입 매핑
# ---------------------------------------------------------------------------


def test_klue_ner_types_count():
    """KLUE-NER 타입은 7개이다."""
    assert KLUE_NER_TYPES == ("OG", "PS", "QT", "LC", "DT", "TI", "QN")
    assert len(KLUE_NER_TYPES) == 7


def test_klue_ner_to_model_var_mapping():
    """KLUE-NER 타입 → 우리 연구 7개 변수 매핑이 정확하다."""
    assert map_klue_ner_type("DT") == ("시간", 1.0)
    assert map_klue_ner_type("LC") == ("장소", 1.0)
    assert map_klue_ner_type("PS") == ("행위자", 1.0)
    assert map_klue_ner_type("OG") == ("행위자", 0.9)
    assert map_klue_ner_type("TI") == ("행위자", 0.85)
    assert map_klue_ner_type("QT") == ("수단", 0.6)
    assert map_klue_ner_type("QN") == ("결과", 0.6)

    # 대소문자 무관
    assert map_klue_ner_type("lc") == ("장소", 1.0)

    # 매핑 불가 타입은 기본값 ('결과', 0.0)
    assert map_klue_ner_type("XX") == ("결과", 0.0)


def test_klue_ner_mapper():
    """KLUENERMapper가 개체 단위/배치 매핑을 수행한다."""
    mapper = KLUENERMapper()
    entities = [("서울", "LC"), ("오늘", "DT"), ("김철수", "PS"), ("알 수 없음", "XX")]
    mapped = mapper.map_entities(entities)

    assert isinstance(mapped[0], MappedKLUENEREntity)
    assert mapped[0].text == "서울" and mapped[0].model_var == "장소"
    assert mapped[1].model_var == "시간"
    assert mapped[2].model_var == "행위자"
    assert mapped[3].model_var == "결과"  # 매핑 불가 → 기본값

    batch = mapper.map_batch([{"entities": entities}, {"entities": []}])
    assert len(batch) == 2 and len(batch[0]) == 4 and len(batch[1]) == 0

    stats = mapper.get_mapping_stats(batch)
    assert stats["total"] == 4
    assert stats["model_var_distribution"]["장소"] == 1


def test_model_var_to_klue_types_reverse():
    """모델 변수 → KLUE 타입 역방향 조회."""
    assert "LC" in MODEL_VAR_TO_KLUE_NER_TYPES["장소"]
    assert "DT" in MODEL_VAR_TO_KLUE_NER_TYPES["시간"]
    assert "PS" in MODEL_VAR_TO_KLUE_NER_TYPES["행위자"]


# ---------------------------------------------------------------------------
# 하이브리드 전략
# ---------------------------------------------------------------------------


@pytest.fixture
def strategy(config_loader):
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    return HybridStrategy(model, reasoner)


def test_hybrid_nli_contradiction_rule_first(strategy):
    """모순 문장 쌍은 규칙 기반 모순 탐지(반대어)가 우선 판정한다."""
    pred = strategy.predict_nli("오늘 회의는 성공했다", "오늘 회의는 실패했다")
    assert pred.label == "contradiction"
    assert pred.source == "rule"
    assert pred.confidence >= 0.6


def test_hybrid_nli_source_is_rule_or_neural_or_abstain(strategy):
    """일반 NLI 예측 소스는 rule/neural/abstain 중 하나이다."""
    pred = strategy.predict_nli("학생이 도서관에서 책을 읽는다", "학생이 책을 읽고 있다")
    assert pred.label in ("entailment", "contradiction", "neutral")
    assert pred.source in ("rule", "neural", "abstain")
    assert 0.0 <= pred.confidence <= 1.0


def test_hybrid_similarity_neural_first(strategy):
    """동일 문장은 신경망 인코더 유사도로 1.0에 가깝게 판정된다."""
    pred = strategy.predict_similarity("오늘 날씨가 좋습니다", "오늘 날씨가 좋습니다")
    assert pred.source == "neural"
    assert abs(float(pred.label) - 1.0) < 1e-6
    assert abs(pred.confidence - 1.0) < 1e-6


def test_hybrid_similarity_range(strategy):
    """서로 다른 문장의 유사도는 [0, 1] 범위이다."""
    pred = strategy.predict_similarity("학생이 공부를 합니다", "내일 비가 옵니다")
    assert 0.0 <= float(pred.label) <= 1.0


def test_hybrid_qa_rule_first(strategy):
    """질문 키워드와 일치하는 변수 값은 규칙 추출기가 우선 반환한다."""
    pred = strategy.predict_qa(
        "오늘 학교에서 학생이 공부를 했어요.", "언제 공부를 했나요?"
    )
    assert pred.source == "rule"
    assert pred.label != ""
    assert pred.label in "오늘 학교에서 학생이 공부를 했어요."


def test_hybrid_qa_abstain_when_no_answer(strategy):
    """답변을 찾을 수 없으면 빈 라벨과 기권 소스를 반환한다."""
    pred = strategy.predict_qa("바나나는 노란색 과일이다.", "언제 공부를 했나요?")
    assert pred.source in ("neural", "abstain")


# ---------------------------------------------------------------------------
# 미니 엔드투엔드 평가
# ---------------------------------------------------------------------------


def test_mini_kornli_evaluation(config_loader):
    """KorNLI 미니 평가: 정확도, ECE 보정 전/후 필드 검증."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    harness = KoreanBenchmarkHarness(model, reasoner)

    samples = [
        {"premise": "오늘 회의는 성공했다", "hypothesis": "오늘 회의는 실패했다", "label": "contradiction"},
        {"premise": "학생이 도서관에서 책을 읽는다", "hypothesis": "학생이 책을 읽고 있다", "label": "entailment"},
        {"premise": "내일 비가 온다", "hypothesis": "학교에 간다", "label": "neutral"},
        {"premise": "오늘 날씨가 좋다", "hypothesis": "오늘 날씨가 좋다", "label": "entailment"},
    ]
    result = harness.evaluate_kornli(samples)

    assert result.dataset == "KorNLI"
    assert result.total_samples == 4
    assert 0.0 <= result.accuracy <= 1.0
    assert result.f1_macro is not None and 0.0 <= result.f1_macro <= 1.0
    assert result.ece_before is not None and 0.0 <= result.ece_before <= 1.0
    assert result.ece_after is not None and 0.0 <= result.ece_after <= 1.0
    assert result.avg_latency_ms >= 0.0


def test_mini_korsts_evaluation(config_loader):
    """KorSTS 미니 평가: 피어슨/스피어맨 범위 검증."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    harness = KoreanBenchmarkHarness(model, reasoner)

    samples = [
        {"sentence_a": "오늘 날씨가 좋다", "sentence_b": "오늘 날씨가 좋다", "score": 5.0},
        {"sentence_a": "오늘 날씨가 좋다", "sentence_b": "내일 비가 온다", "score": 1.0},
        {"sentence_a": "학생이 공부를 한다", "sentence_b": "학생이 공부를 한다", "score": 5.0},
    ]
    result = harness.evaluate_korsts(samples)

    assert result.dataset == "KorSTS"
    assert result.total_samples == 3
    assert result.pearson_r == result.pearson_r  # not NaN
    assert -1.0 <= result.pearson_r <= 1.0
    assert -1.0 <= result.spearman_rho <= 1.0


def test_mini_klue_ner_evaluation(config_loader):
    """KLUE NER 미니 평가: 매핑 기반 F1 산출."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    harness = KoreanBenchmarkHarness(model, reasoner)

    samples = [
        {"text": "오늘 서울에서 김철수가 일했다.", "entities": [("서울", "LC"), ("오늘", "DT"), ("김철수", "PS")]},
        {"text": "내일 부산으로 출장 간다.", "entities": [("내일", "DT"), ("부산", "LC")]},
    ]
    result = harness.evaluate_klue_ner(samples)

    assert result.dataset == "KLUE"
    assert result.total_samples == 2
    assert result.f1_macro is not None
    assert 0.0 <= result.f1_macro <= 1.0


# ---------------------------------------------------------------------------
# 한계 2: KorQuAD QA 검증 (축약 샘플)
# ---------------------------------------------------------------------------


def test_mini_korquad_qa_evaluation(config_loader):
    """KorQuAD QA 미니 평가: 축약 샘플로 QA span 헤드 검증."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    harness = KoreanBenchmarkHarness(model, reasoner)

    # 축약 KorQuAD 스타일 샘플 (지문 / 질문 / 정답)
    samples = [
        {
            "context": "오늘 서울에서 김철수가 공부를 했어요.",
            "question": "누가 공부를 했나요?",
            "answer_text": "김철수",
        },
        {
            "context": "내일 부산으로 출장 간다.",
            "question": "어디로 가나요?",
            "answer_text": "부산",
        },
        {
            "context": "학생이 도서관에서 책을 읽고 있다.",
            "question": "어디에서 책을 읽나요?",
            "answer_text": "도서관",
        },
        {
            "context": "버스를 타고 학교에 갔어요.",
            "question": "어떤 수단으로 갔나요?",
            "answer_text": "버스",
        },
        {
            "context": "공부를 해서 시험에 합격했다.",
            "question": "무엇을 했나요?",
            "answer_text": "공부를",
        },
        {
            "context": "오늘 날씨가 좋아서 산책했다.",
            "question": "왜 산책했나요?",
            "answer_text": "날씨가",
        },
        {
            "context": "만약 비가 오면 우산을 쓴다.",
            "question": "무엇을 쓰나요?",
            "answer_text": "우산을",
        },
        {
            "context": "따라서 프로젝트는 성공했다.",
            "question": "결과는 무엇인가요?",
            "answer_text": "성공했다",
        },
    ]
    result = harness.evaluate_korquad(samples)

    assert result.dataset == "KorQuAD"
    assert result.total_samples == 8
    assert result.exact_match is not None and 0.0 <= result.exact_match <= 1.0
    assert result.f1_qa is not None and 0.0 <= result.f1_qa <= 1.0
    assert result.avg_latency_ms >= 0.0


# ---------------------------------------------------------------------------
# 한계 3: Platt 신뢰도 보정기 일반화 (train/validation 분리)
# ---------------------------------------------------------------------------


@torch.random.fork_rng(devices=[])
def test_platt_calibrator_generalization(config_loader):
    """Platt 보정기: train으로 학습, validation으로 일반화 성능 측정."""
    # The tiny model has random initial weights; fix and restore the CPU RNG so
    # the two-example validation assertion is repeatable and order-independent.
    torch.manual_seed(0)
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    harness = KoreanBenchmarkHarness(model, reasoner)

    # KorNLI 스타일 샘플 (train/validation 분리)
    all_samples = [
        {"premise": "오늘 회의는 성공했다", "hypothesis": "오늘 회의는 실패했다", "label": "contradiction"},
        {"premise": "학생이 도서관에서 책을 읽는다", "hypothesis": "학생이 책을 읽고 있다", "label": "entailment"},
        {"premise": "내일 비가 온다", "hypothesis": "학교에 간다", "label": "neutral"},
        {"premise": "오늘 날씨가 좋다", "hypothesis": "오늘 날씨가 좋다", "label": "entailment"},
        {"premise": "그는 밥을 먹었다", "hypothesis": "그는 밥을 안 먹었다", "label": "contradiction"},
        {"premise": "아이들이 공원에서 뛴다", "hypothesis": "아이들이 밖에서 놀고 있다", "label": "entailment"},
        {"premise": "회의가 끝났다", "hypothesis": "회의가 시작됐다", "label": "contradiction"},
        {"premise": "책을 읽는다", "hypothesis": "책을 읽고 있다", "label": "entailment"},
    ]

    # 앞 6개: train, 뒤 2개: validation
    train_samples = all_samples[:6]
    val_samples = all_samples[6:]

    # Train으로 Platt 보정기 학습
    raw_confs, accuracies = [], []
    for s in train_samples:
        pred = harness.strategy.predict_nli(s["premise"], s["hypothesis"])
        raw_confs.append(pred.raw_confidence)
        accuracies.append(1.0 if pred.label == s["label"] else 0.0)
    model.fit_nli_calibrator(raw_confs, accuracies)

    # Validation으로 보정 전/후 ECE 측정
    val_raw, val_acc, val_cal = [], [], []
    for s in val_samples:
        pred = harness.strategy.predict_nli(s["premise"], s["hypothesis"])
        val_raw.append(pred.raw_confidence)
        val_acc.append(1.0 if pred.label == s["label"] else 0.0)
        val_cal.append(model.calibrate_nli_confidence(pred.raw_confidence))

    from brain_engine.calibration import expected_calibration_error

    ece_before = expected_calibration_error(val_raw, val_acc)
    ece_after = expected_calibration_error(val_cal, val_acc)

    # 보정 후 ECE가 보정 전보다 작거나 유사해야 함 (일반화)
    assert 0.0 <= ece_before <= 1.0
    assert 0.0 <= ece_after <= 1.0
    assert ece_after <= ece_before + 0.1  # 일반화 성능 저하 제한


# ---------------------------------------------------------------------------
# NLI 미세조정 검증
# ---------------------------------------------------------------------------


def test_nli_finetuned_model_exists():
    """NLI 미세조정 모델 가중치 파일이 존재하고 필요한 키를 포함한다."""
    model_path = Path("models/korean_encoder_nli.pt")
    assert model_path.exists(), f"NLI 미세조정 모델이 없습니다: {model_path}"

    ckpt = torch.load(model_path, map_location="cpu")
    assert "encoder" in ckpt, "체크포인트에 encoder 가중치가 없음"
    assert "nli_head" in ckpt, "체크포인트에 nli_head 가중치가 없음"
    assert "config" in ckpt, "체크포인트에 config가 없음"


def test_nli_finetune_result_exists():
    """NLI 미세조정 결과 파일이 존재한다."""
    result_path = Path("data/evaluation/results/nli_finetune_result.json")
    assert result_path.exists(), f"NLI 미세조정 결과 파일이 없습니다: {result_path}"

    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["task"] == "korean_encoder_nli_finetuning"
    assert "final_train_acc" in result
    assert "final_val_acc" in result
    assert "history" in result
    assert "model_path" in result


def test_load_nli_finetuned_weights(config_loader):
    """미세조정된 NLI 가중치를 모델에 로드할 수 있다."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    ckpt = torch.load("models/korean_encoder_nli.pt", map_location="cpu")
    model.encoder.load_state_dict(ckpt["encoder"])
    model.nli_head.load_state_dict(ckpt["nli_head"])

    # 로드 후 forward가 정상 동작하는지 확인
    import torch as _torch

    input_ids = _torch.tensor([[1, 2, 3, 4, 5]], dtype=_torch.long)
    mask = _torch.tensor([[1, 1, 1, 1, 1]], dtype=_torch.long)
    with _torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "nli_logits" in output
    assert output["nli_logits"].shape == (1, config.nli_classes)
