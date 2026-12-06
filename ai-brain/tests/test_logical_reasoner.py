"""
단위 테스트: LogicalReasoner (논리 추론 엔진)

검증 항목:
  - 인과 관계 추출 (연결사 기반)
  - 모순 탐지 (반대어, 부정 패턴, 명시적 반대)
  - 가설 검증 (전제 지원, 충돌 전제)
  - 추론 체인 구성 (다단계 논리 연결)
  - 인과 관계/모순 관계 저장소
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.logical_reasoner import (
    LogicalReasoner,
    CausalRelation,
    Contradiction,
    HypothesisVerification,
    ReasoningChain,
)


# ---------------------------------------------------------------------------
# 테스트 데이터
# ---------------------------------------------------------------------------

TEXT_WITH_CAUSAL = """
기온이 상승하면 빙하가 녹습니다. 따라서 해수면이 상승합니다.
비 오는 날에는 도로가 미끄러워지므로 사고 위험이 증가합니다.
공부를 열심히 하면 성적이 향상됩니다.
"""

STATEMENTS_WITH_CONTRADICTION = [
    "이 프로젝트는 성공할 것이다",
    "이 프로젝트는 실패할 것이다",
    "날씨가 맑다",
    "날씨가 맑지 않다",
    "매출이 증가했다",
    "매출이 감소했다",
]

STATEMENTS_WITHOUT_CONTRADICTION = [
    "이 프로젝트는 성공할 것이다",
    "날씨가 맑다",
    "매출이 증가했다",
]

HYPOTHESIS_SUPPORTED = {
    "hypothesis": "인공지능이 의료 진단을 개선한다",
    "premises": [
        "인공지능은 의료 영상을 분석할 수 있다",
        "의료 영상 분석은 진단 정확도를 높인다",
        "인공지능은 의료 데이터를 처리한다",
    ],
}

HYPOTHESIS_CONTRADICTED = {
    "hypothesis": "이 프로젝트는 성공할 것이다",
    "premises": [
        "이 프로젝트는 실패할 것이다",
        "프로젝트 예산이 삭감되었다",
    ],
}


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_reasoner_instantiation():
    """LogicalReasoner 정상 인스턴스화."""
    reasoner = LogicalReasoner()
    assert reasoner is not None
    assert reasoner.max_reasoning_steps == 10


def test_reasoner_with_config_loader():
    """설정 로더와 함께 인스턴스화."""
    config = {
        "version": "1.0.0",
        "logical_reasoner": {
            "max_reasoning_steps": 5,
        },
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        reasoner = LogicalReasoner(config_loader=loader)
        assert reasoner.max_reasoning_steps == 5
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 인과 관계 추출
# ---------------------------------------------------------------------------


def test_extract_causal_relations():
    """인과 관계 추출."""
    reasoner = LogicalReasoner()
    relations = reasoner.extract_causal_relations(TEXT_WITH_CAUSAL)

    assert len(relations) > 0
    assert all(isinstance(r, CausalRelation) for r in relations)
    assert all(r.confidence > 0 for r in relations)
    assert all(r.connector for r in relations)


def test_extract_causal_relation_structure():
    """인과 관계 구조 검증."""
    reasoner = LogicalReasoner()
    relations = reasoner.extract_causal_relations(
        "기온이 상승하면 빙하가 녹습니다. 따라서 해수면이 상승합니다."
    )

    assert len(relations) >= 1
    first = relations[0]
    assert first.cause
    assert first.effect
    assert first.connector
    assert 0.0 < first.confidence <= 1.0


def test_causal_confidence_levels():
    """연결사 유형별 신뢰도."""
    reasoner = LogicalReasoner()

    # 강한 연결사
    strong = reasoner.extract_causal_relations("비오면 도로가 미끄러우므로 사고가 난다. 따라서 조심해야 한다.")
    # "따라서"는 강한 연결사
    strong_rels = [r for r in strong if r.connector == "따라서"]
    if strong_rels:
        assert strong_rels[0].confidence >= 0.85


def test_no_causal_relation():
    """인과 관계가 없는 텍스트."""
    reasoner = LogicalReasoner()
    relations = reasoner.extract_causal_relations("안녕하세요. 오늘 날씨가 좋습니다.")
    assert len(relations) == 0


# ---------------------------------------------------------------------------
# 테스트: 모순 탐지
# ---------------------------------------------------------------------------


def test_detect_contradictions():
    """모순 관계 탐지."""
    reasoner = LogicalReasoner()
    contradictions = reasoner.detect_contradictions(STATEMENTS_WITH_CONTRADICTION)

    assert len(contradictions) > 0
    assert all(isinstance(c, Contradiction) for c in contradictions)


def test_detect_antonym_contradiction():
    """반대어 기반 모순 탐지."""
    reasoner = LogicalReasoner()
    contradictions = reasoner.detect_contradictions(
        ["매출이 증가했다", "매출이 감소했다"]
    )
    assert len(contradictions) >= 1
    assert contradictions[0].confidence > 0


def test_detect_negation_contradiction():
    """부정 패턴 기반 모순 탐지."""
    reasoner = LogicalReasoner()
    contradictions = reasoner.detect_contradictions(
        ["날씨가 맑다", "날씨가 맑지 않다"]
    )
    assert len(contradictions) >= 1


def test_no_contradiction():
    """모순이 없는 경우."""
    reasoner = LogicalReasoner()
    contradictions = reasoner.detect_contradictions(STATEMENTS_WITHOUT_CONTRADICTION)
    assert len(contradictions) == 0


def test_contradiction_structure():
    """모순 관계 구조 검증."""
    reasoner = LogicalReasoner()
    contradictions = reasoner.detect_contradictions(
        ["이 프로젝트는 성공할 것이다", "이 프로젝트는 실패할 것이다"]
    )
    assert len(contradictions) >= 1
    c = contradictions[0]
    assert c.statement_a
    assert c.statement_b
    assert c.reason
    assert 0.0 < c.confidence <= 1.0


# ---------------------------------------------------------------------------
# 테스트: 가설 검증
# ---------------------------------------------------------------------------


def test_verify_hypothesis_supported():
    """지원되는 가설 검증."""
    reasoner = LogicalReasoner()
    result = reasoner.verify_hypothesis(
        HYPOTHESIS_SUPPORTED["hypothesis"],
        HYPOTHESIS_SUPPORTED["premises"],
    )

    assert result.hypothesis == HYPOTHESIS_SUPPORTED["hypothesis"]
    assert result.is_valid is True
    assert result.confidence > 0.5
    assert len(result.supporting_premises) > 0
    assert len(result.conflicting_premises) == 0


def test_verify_hypothesis_contradicted():
    """모순되는 가설 검증."""
    reasoner = LogicalReasoner()
    result = reasoner.verify_hypothesis(
        HYPOTHESIS_CONTRADICTED["hypothesis"],
        HYPOTHESIS_CONTRADICTED["premises"],
    )

    assert result.hypothesis == HYPOTHESIS_CONTRADICTED["hypothesis"]
    assert result.is_valid is False
    assert len(result.conflicting_premises) > 0


def test_verify_hypothesis_empty():
    """빈 가설 검증."""
    reasoner = LogicalReasoner()
    result = reasoner.verify_hypothesis("", ["전제"])

    assert result.is_valid is False
    assert result.confidence == 0.0


def test_hypothesis_verification_structure():
    """가설 검증 결과 구조 검증."""
    reasoner = LogicalReasoner()
    result = reasoner.verify_hypothesis(
        "테스트 가설",
        ["테스트 전제"],
    )

    assert isinstance(result.is_valid, bool)
    assert 0.0 <= result.confidence <= 1.0
    assert result.reason != ""


# ---------------------------------------------------------------------------
# 테스트: 추론 체인
# ---------------------------------------------------------------------------


def test_build_reasoning_chain():
    """추론 체인 구성."""
    reasoner = LogicalReasoner()
    chain = reasoner.build_reasoning_chain(
        initial_premise="모든 인간은 죽는다",
        intermediate_steps=["소크라테스는 인간이다"],
        final_conclusion="소크라테스는 죽는다",
    )

    assert chain.chain_id
    assert len(chain.steps) == 3  # premise, intermediate, conclusion
    assert chain.final_conclusion == "소크라테스는 죽는다"
    assert chain.overall_confidence > 0
    assert chain.is_valid is True


def test_reasoning_chain_steps():
    """추론 체인 단계 검증."""
    reasoner = LogicalReasoner()
    chain = reasoner.build_reasoning_chain(
        initial_premise="A이다",
        intermediate_steps=["B이다", "C이다"],
        final_conclusion="D이다",
    )

    assert chain.steps[0]["type"] == "premise"
    assert chain.steps[1]["type"] == "intermediate"
    assert chain.steps[2]["type"] == "intermediate"
    assert chain.steps[3]["type"] == "conclusion"

    # 신뢰도가 단계별로 감쇠해야 함
    assert chain.steps[0]["confidence"] > chain.steps[-1]["confidence"]


def test_reasoning_chain_max_steps():
    """최대 추론 단계 제한."""
    reasoner = LogicalReasoner(max_reasoning_steps=3)
    chain = reasoner.build_reasoning_chain(
        initial_premise="A",
        intermediate_steps=["B", "C", "D", "E"],  # 4개지만 3개까지만
        final_conclusion="F",
    )

    # premise(1) + intermediate(2개) + conclusion(1) = 4개
    assert len(chain.steps) <= 4


# ---------------------------------------------------------------------------
# 테스트: 저장소 및 초기화
# ---------------------------------------------------------------------------


def test_causal_relations_storage():
    """인과 관계 저장소."""
    reasoner = LogicalReasoner()
    reasoner.extract_causal_relations("비오면 도로가 미끄러우므로 사고가 난다.")
    relations = reasoner.get_causal_relations()
    assert len(relations) >= 1


def test_contradictions_storage():
    """모순 관계 저장소."""
    reasoner = LogicalReasoner()
    reasoner.detect_contradictions(["매출이 증가했다", "매출이 감소했다"])
    contradictions = reasoner.get_contradictions()
    assert len(contradictions) >= 1


def test_clear():
    """저장소 초기화."""
    reasoner = LogicalReasoner()
    reasoner.extract_causal_relations("A이므로 B이다.")
    assert len(reasoner.get_causal_relations()) >= 1

    reasoner.clear()
    assert len(reasoner.get_causal_relations()) == 0
    assert len(reasoner.get_contradictions()) == 0


# ---------------------------------------------------------------------------
# 테스트: 데이터 클래스
# ---------------------------------------------------------------------------


def test_causal_relation_creation():
    """CausalRelation 데이터 클래스 생성."""
    rel = CausalRelation(
        cause="기온 상승",
        effect="빙하 녹음",
        confidence=0.85,
        connector="따라서",
    )
    assert rel.cause == "기온 상승"
    assert rel.effect == "빙하 녹음"
    assert rel.confidence == 0.85


def test_contradiction_creation():
    """Contradiction 데이터 클래스 생성."""
    con = Contradiction(
        statement_a="성공했다",
        statement_b="실패했다",
        confidence=0.75,
        reason="반대어 쌍 감지",
    )
    assert con.statement_a == "성공했다"
    assert con.confidence == 0.75


def test_hypothesis_verification_creation():
    """HypothesisVerification 데이터 클래스 생성."""
    hv = HypothesisVerification(
        hypothesis="테스트",
        is_valid=True,
        confidence=0.8,
        supporting_premises=["전제1"],
        conflicting_premises=[],
        reason="검증 통과",
    )
    assert hv.hypothesis == "테스트"
    assert hv.is_valid is True


def test_reasoning_chain_creation():
    """ReasoningChain 데이터 클래스 생성."""
    rc = ReasoningChain(
        chain_id="chain_001",
        steps=[{"step": 1, "type": "premise", "content": "A", "confidence": 1.0}],
        final_conclusion="B",
        overall_confidence=0.9,
        is_valid=True,
    )
    assert rc.chain_id == "chain_001"
    assert rc.final_conclusion == "B"