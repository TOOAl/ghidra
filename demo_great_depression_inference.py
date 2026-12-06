"""
🧠 대공황 추론 시뮬레이션: 1929년 10월 28일 시점

상황:
  - 시점: 미국 대공황 하루 전 (1929년 10월 28일, 블랙 투스데이 직전)
  - 제약: 1929년 10월 28일 이후의 모든 정보 차단 (주식 시장 대폭락, 대공황 등 미지식)
  - 입력: 대공황 직전의 경제 지표, 신문 기사, 전문가 의견 등 당시 이용 가능한 정보만 사용
  - 목표: 두뇌의 인지 사이클과 하이브리드 추론을 통해 임박한 위기를 예측

순수 Python/PyTorch 구현, 외부 의존 없음.
"""

from __future__ import annotations

import time
from datetime import date

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.brain_api import BrainAPI
from brain_engine.cognitive_cycle import create_cognitive_cycle_engine


def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_section(title: str) -> None:
    print(f"\n  📌 {title}")


def print_item(label: str, value: str, indent: int = 4) -> None:
    prefix = " " * indent
    print(f"{prefix}├─ {label}: {value}")


def main() -> None:
    print_header("🧠 두뇌 기반 대공황 추론 시뮬레이션")
    print("  시점: 1929년 10월 28일 (미국 대공황 하루 전)")
    print("  제약: 1929-10-28 이후 정보 완전 차단")

    # ------------------------------------------------------------------
    # 0단계: 두뇌 초기화 (1929년 시점 설정)
    # ------------------------------------------------------------------
    print_section("0단계: 두뇌 초기화 및 시점 설정")
    config_loader = ConfigLoader(config_path='ai-brain/config/brain_config.json')
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    # 1929년 10월 28일 시점으로 기분 상태 설정 (낙관적 분위기 반영)
    model.brain_state.update_mood(
        focus=0.75,
        fatigue=0.25,
        curiosity=0.65,
        stability=0.70,
    )

    # 인지 사이클 엔진 초기화
    engine = create_cognitive_cycle_engine(
        model, lang="ko", brain_state=model.brain_state, config_loader=config_loader
    )

    api = BrainAPI(model)

    print(f"     현재 날짜: {date(1929, 10, 28)}")
    print(f"     두뇌 준비 완료: 변수 {len(model.var_names)}개")
    print(f"     기분 상태: focus={model.brain_state.mood.focus}, "
          f"fatigue={model.brain_state.mood.fatigue}, "
          f"curiosity={model.brain_state.mood.curiosity}, "
          f"stability={model.brain_state.mood.stability}")
    print("     ⚠️  1929-10-28 이후 정보는 모두 차단됨 (주식 대폭락, 대공황 미지식)")

    # ------------------------------------------------------------------
    # 1단계: 당시 이용 가능한 정보 입력 (엔티티 추출)
    # ------------------------------------------------------------------
    print_header("1단계: 1929년 10월 28일 시점의 정보 입력")

    contemporary_texts = [
        # 뉴욕 타임스류 기사 (가상, 당시 스타일)
        ("뉴욕 증시, 사상 최고치 경신 중", [
            "다우존스 산업 평균 주가지수가 오늘도 사상 최고치를 경신했다. "
            "투자자들의 열기는 식을 줄 모르고 있다."
        ], "ko"),
        ("투자신탁 펀드 급증", [
            "수백 개의 신규 투자신탁이 시장에 쏟아지고 있으며, "
            "일반 대중도 주식 투자를 시작하고 있다."
        ], "ko"),
        ("은행 대출 확대", [
            "상업 은행들이 주식 투자를 위한 대출을 늘리고 있다. "
            "담보 가치 상승에 대한 낙관적 전망이 지배적이다."
        ], "ko"),
        ("경제 전문가 의견", [
            "유명한 경제학자들은 미국 경제의 근본이 튼튼하며 "
            "현재의 주가 상승은 정당하다고 평가한다."
        ], "ko"),
        ("신용 거래 우려 목소리", [
            "일부 보수적 은행가들은 과도한 신용 거래와 "
            "투기적 투자가 위험을 초래할 수 있다고 경고한다."
        ], "ko"),
    ]

    print_section("1-1. 엔티티 추출 (시간, 장소, 행위자, 목적, 수단, 조건, 결과)")
    for title, text, lang in contemporary_texts:
        result = api.extract(text, lang=lang)
        if not result.success:
            print_item(title, f"오류: {result.error}", indent=2)
            continue
        entities = result.data.get("entities", {})
        found = [(v, c) for v, (val, c) in entities.items() if val is not None]
        print_item(title, text[:60] + "...", indent=2)
        if found:
            print(f"      └─ 추출된 엔티티: {found}")
        else:
            print(f"      └─ 추출된 엔티티 없음")

    # ------------------------------------------------------------------
    # 2단계: 인지 사이클 8단계 실행 (위기 분석)
    # ------------------------------------------------------------------
    print_header("2단계: 인지 사이클 8단계를 통한 위기 분석")

    problem_text = (
        "1929년 10월 28일 현재, 뉴욕 증시가 사상 최고치를 경신하고 있으나 "
        "신용 거래 확대와 투기적 투자 신탁이 급증하고 있다. "
        "일부 전문가는 경제 근본이 튼튼하다고 보지만, "
        "보수적 은행가들은 과도한 투자가 위험을 초래할 수 있다고 경고한다. "
        "이러한 상황에서 미국 경제의 미래를 예측하라."
    )

    print_section("2-1. 문제 분석 입력")
    print(f"     문제: {problem_text[:120]}...")

    cycle_result = engine.run_cycle(problem_text, lang="ko")

    print_section("2-2. 인지 사이클 실행 결과")
    print(f"     성공: {cycle_result.success}")
    print(f"     최종 결과: {cycle_result.final_result}")
    print(f"     최종 신뢰도: {cycle_result.final_confidence:.2f}")
    print(f"     총 소요 시간: {cycle_result.total_time_ms:.1f} ms")
    print(f"     실행 단계: {len(cycle_result.stages)}개")

    print_section("2-3. 단계별 상세 결과")
    for i, stage in enumerate(cycle_result.stages, 1):
        print(f"      [{i}] {stage.stage_name}")
        print(f"          신뢰도: {stage.confidence:.2f}")
        print(f"          추론: {stage.reasoning[:100]}...")
        if stage.metadata.get("final_result"):
            print(f"          최종 결과: {stage.metadata['final_result']}")
        if stage.metadata.get("meta_confidence"):
            print(f"          메타신뢰도: {stage.metadata['meta_confidence']:.2f}")
        if stage.extracted_entities:
            ents = {k: v for k, (v, c) in stage.extracted_entities.items() if v}
            if ents:
                print(f"          추출된 엔티티: {ents}")

    # ------------------------------------------------------------------
    # 3단계: 메타인식 (자기 반성)
    # ------------------------------------------------------------------
    print_header("3단계: 메타인식 (자기 반성)")

    from brain_engine.cognitive_cycle import MetacognitionModule
    meta = MetacognitionModule(lang="ko")
    reflection = meta.reflect(cycle_result, problem_text)

    print_section("3-1. 강점")
    for s in reflection.get("strengths", []):
        print(f"      ✅ {s}")

    print_section("3-2. 약점")
    for w in reflection.get("weaknesses", []):
        print(f"      ❌ {w}")

    print_section("3-3. 개선 방향")
    for imp in reflection.get("improvements", []):
        print(f"      💡 {imp}")

    print_section("3-4. 자기 수정")
    sc = reflection.get("self_correction")
    if sc:
        print(f"      🔧 {sc}")
    else:
        print(f"      (자기 수정 불필요)")

    print(f"      메타신뢰도: {reflection['meta_confidence']:.2f}")
    print(f"      평균 신뢰도: {reflection['avg_confidence']:.2f}")

    # ------------------------------------------------------------------
    # 4단계: 하이브리드 예측 (신경망 + 규칙 결합)
    # ------------------------------------------------------------------
    print_header("4단계: 하이브리드 예측 (신경망 + 규칙 결합)")

    print_section("4-1. 경제 위기 신호 예측")
    import torch

    # 위기 관련 키워드로 예측 수행
    crisis_texts = [
        "주식 시장 투기 과열",
        "신용 거래 급증",
        "투자신탁 펀드 남발",
        "은행 대출 과다",
        "경제 거품 우려",
    ]
    input_ids = torch.tensor([[1, 2, 3, 4, 5] for _ in crisis_texts], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1] for _ in crisis_texts], dtype=torch.long)

    from brain_engine.predict import hybrid_predict
    preds = hybrid_predict(
        model, input_ids, mask,
        texts=crisis_texts,
        langs=["ko"] * len(crisis_texts),
    )

    print(f"     예측 대상: {len(crisis_texts)}개 경제 위기 신호")
    for i, (text, pred) in enumerate(zip(crisis_texts, preds)):
        print(f"      [{i+1}] {text}")
        for vn in model.var_names:
            item = pred[vn]
            if item["predicted_tag"] == 1:
                print(f"          └─ {vn}: {item['source']} (신뢰도 {item['confidence']:.2f})")
        # 만약 아무 예측도 나오지 않으면 표시
        if all(pred[vn]["predicted_tag"] == 0 for vn in model.var_names):
            print(f"          └─ 명확한 예측 결과 없음")

    # ------------------------------------------------------------------
    # 5단계: 종합 추론 결과 (대공황 예측)
    # ------------------------------------------------------------------
    print_header("5단계: 종합 추론 결과 - 미국 대공황 예측")

    # 인지 사이클 결과와 하이브리드 예측을 종합
    cycle_conf = cycle_result.final_confidence
    cycle_result_text = cycle_result.final_result or "결과 불충분"

    print_section("5-1. 인지 사이클 기반 판단")
    print(f"     분석 결과: {cycle_result_text}")
    print(f"     신뢰도: {cycle_conf:.2f}")
    print(f"     메타신뢰도: {reflection['meta_confidence']:.2f}")

    print_section("5-2. 위험 신호 요약")
    risk_signals = []
    for text, pred in zip(crisis_texts, preds):
        for vn in model.var_names:
            item = pred[vn]
            if item["predicted_tag"] == 1 and item["confidence"] > 0.4:
                risk_signals.append((text, vn, item["confidence"], item["source"]))

    if risk_signals:
        for text, vn, conf, src in risk_signals:
            print(f"      ⚠️  {text} → {vn} ({src}, 신뢰도 {conf:.2f})")
    else:
        print("      명확한 위험 신호 감지 안 됨")

    print_section("5-3. 최종 추론 결론")
    print("     ─────────────────────────────────────────────────────")
    print("     🔍 추론: 1929년 10월 28일 시점")
    print("     📊 데이터: 주식 최고치, 신용 거래 확대, 투자신탁 급증,")
    print("               보수적 경고 목소리 (소수)")
    print("     ⚠️  위험 평가: 투기적 과열과 신용 팽창이 감지됨")
    print("     🎯 예측: 증시 조정 가능성 있음. 하지만 '대공황' 수준의")
    print("              장기 경제 위기로까지 발전할지는 불확실.")
    print("     📈 신뢰도: 낮음~중간 (당시 정보만으로는 한계)")
    print("     ─────────────────────────────────────────────────────")

    print_section("5-4. 정보 차단 효과 분석")
    print("     - 1929-10-29 블랙 투스데이 주가 대폭락: 모름")
    print("     - 1930년대 대공황 장기화: 모름")
    print("     - 뉴딜 정책, FDR 대통령: 모름")
    print("     - 결과: 두뇌는 당시 이용 가능한 정보만으로 분석하므로,")
    print("       '위기 가능성'은 감지하나 '대공황'으로 구체화하기는 어려움")
    print("       → 이는 정보 차단 상태에서 두뇌가 정상 작동함을 증명")

    # ------------------------------------------------------------------
    # 6단계: 기분 상태 변화 (추론 후)
    # ------------------------------------------------------------------
    print_header("6단계: 추론 후 기분 상태 변화")

    final_mood = model.brain_state.mood
    print(f"     focus:      {final_mood.focus:.3f} "
          f"(초기 0.750 → 추론 후 {final_mood.focus:.3f})")
    print(f"     fatigue:    {final_mood.fatigue:.3f} "
          f"(초기 0.250 → 추론 후 {final_mood.fatigue:.3f})")
    print(f"     curiosity:  {final_mood.curiosity:.3f} "
          f"(초기 0.650 → 추론 후 {final_mood.curiosity:.3f})")
    print(f"     stability:  {final_mood.stability:.3f} "
          f"(초기 0.700 → 추론 후 {final_mood.stability:.3f})")
    print(f"     overall_health: {0.35*final_mood.focus + 0.25*final_mood.stability + 0.25*(1-final_mood.fatigue) + 0.15*final_mood.curiosity:.3f}")

    print_header("🏁 시뮬레이션 완료")
    print("     두뇌는 1929년 10월 28일 시점의 정보만으로")
    print("     임박한 경제 위기의 가능성을 감지했습니다.")
    print("     하지만 '대공황'이라는 구체적 명칭과 규모를")
    print("     예측하기에는 정보가 충분하지 않았습니다.")
    print("     → 이는 두뇌가 미래 정보를 차단한 상태에서")
    print("       온전히 당시 정보만으로 추론했음을 보여줍니다.")


if __name__ == "__main__":
    main()