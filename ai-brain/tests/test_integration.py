"""
통합 테스트: 전체 시스템 엔드투엔드

검증 항목:
  - 설정 로더 → 모델 → 추출기 → 정적 검증기 전체 흐름
  - 인지 사이클 8단계 실행
  - BrainAPI (mood_state, brain_health, extract)
  - 영구 저장소 저장/로드 후 인지 사이클 재실행
  - 스레드 안전성 (동시 추출 + 기분 조회)
"""

from __future__ import annotations

import threading

import torch
import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.brain_api import BrainAPI
from brain_engine.persistence import BrainPersistence
from brain_engine.cognitive_cycle import create_cognitive_cycle_engine
from brain_engine.subword_tokenizer import SubwordTokenizer
from brain_engine.quantized_knowledge_base import CognitiveKnowledgeBase


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def model():
    """통합 테스트용 모델 인스턴스."""
    config_loader = ConfigLoader(
        config_path="ai-brain/config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(config_loader=config_loader)
    return HybridRuleNeuralModel(config=config, config_loader=config_loader), config_loader


# ---------------------------------------------------------------------------
# 테스트: 전체 흐름
# ---------------------------------------------------------------------------


def test_full_pipeline(model):
    """설정 로더 → 모델 → 추출기 → 정적 검증기 전체 흐름."""
    model_instance, config_loader = model

    # 1. 추출기
    result = model_instance.rule_extractor.extract(
        "오늘 학교에서 공부해요", lang="ko"
    )
    assert result["시간"][0] == "오늘"
    assert result["장소"][0] == "학교"

    # 2. 정적 검증기
    from brain_engine.static_verifier import verify_extraction
    verified = verify_extraction(
        result, "오늘 학교에서 공부해요", "ko", model_instance.static_verifier
    )
    assert verified["시간"][0] == "오늘"
    assert verified["장소"][0] == "학교"

    # 3. 인지 사이클
    tokenizer = SubwordTokenizer(vocab_size=1000)
    tokenizer.vocab.update(tokenizer.special_tokens)
    tokenizer.inv_vocab.update({v: k for k, v in tokenizer.special_tokens.items()})
    kb = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=config_loader.get_int("model", "d_model"))

    engine = create_cognitive_cycle_engine(
        model_instance, lang="ko",
        brain_state=model_instance.brain_state, config_loader=config_loader,
    )
    cycle_result = engine.run_cycle(
        "오늘 학교에서 공부하는 학생이 문제를 해결해야 합니다", lang="ko"
    )
    assert cycle_result.success is True
    assert cycle_result.final_confidence > 0


def test_brain_api(model):
    """BrainAPI 엔드포인트 테스트."""
    model_instance, _ = model
    api = BrainAPI(model_instance)

    # mood_state
    mood_result = api.mood_state()
    assert mood_result.success is True
    assert "focus" in mood_result.data
    assert "fatigue" in mood_result.data
    assert "curiosity" in mood_result.data
    assert "stability" in mood_result.data
    assert "overall_health" in mood_result.data

    # brain_health
    health_result = api.brain_health()
    assert health_result.success is True
    assert "overall_health" in health_result.data

    # extract
    extract_result = api.extract("내일 도서관에서 만나자", lang="ko")
    assert extract_result.success is True
    assert "entities" in extract_result.data


def test_hybrid_predict(model):
    """하이브리드 예측 테스트."""
    model_instance, _ = model
    from brain_engine.predict import hybrid_predict

    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)

    preds = hybrid_predict(
        model_instance, input_ids, mask,
        texts=["오늘 학교에서 공부해요", "내일 도서관에서 만나자"],
        langs=["ko", "ko"],
    )
    assert len(preds) == 2
    for pred in preds:
        for vn in model_instance.var_names:
            assert vn in pred
            assert "predicted_tag" in pred[vn]
            assert "confidence" in pred[vn]
            assert "source" in pred[vn]


def test_persistence_save_load_cycle(model):
    """영구 저장소 저장/로드 후 인지 사이클 재실행."""
    model_instance, config_loader = model

    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_brain")
        persistence = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence.save(model_instance)

        # 로드
        model2 = HybridRuleNeuralModel(
            config=HybridConfig(config_loader=config_loader),
            config_loader=config_loader,
        )
        persistence2 = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence2.load(model2)

        # 로드 후 인지 사이클 재실행
        engine = create_cognitive_cycle_engine(
            model2, lang="ko",
            brain_state=model2.brain_state, config_loader=config_loader,
        )
        result = engine.run_cycle("테스트 문제입니다", lang="ko")
        assert result.success is True


def test_thread_safety_concurrent(model):
    """동시 추출 + 기분 조회 스레드 안전성."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    errors = []

    def worker(thread_id):
        try:
            for i in range(20):
                model_instance.rule_extractor.extract(
                    f"테스트 {thread_id}-{i}", lang="ko"
                )
                api.mood_state()
        except Exception as e:
            errors.append(str(e))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"