#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KorQuAD QA 평가용 축약 샘플 생성 및 평가 스크립트

공식 KorQuAD dev set(794MB)을 다운로드할 수 없는 환경을 위해,
한국어 기계 독해 QA 샘플을 수작업으로 구성하여 QA span 헤드를 평가한다.

사용 예:
    python tests/evaluation/korquad_sample.py
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Optional

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain_engine.config_loader import ConfigLoader
from brain_engine.hybrid_strategy import HybridStrategy
from brain_engine.logical_reasoner import LogicalReasoner
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 축약 KorQuAD 스타일 샘플 (한국어 기계 독해 QA)
# ---------------------------------------------------------------------------

KORQUAD_SAMPLES = [
    {
        "id": "korquad_sample_001",
        "context": "오늘 서울에서 김철수가 공부를 했어요.",
        "question": "누가 공부를 했나요?",
        "answer_text": "김철수",
        "answer_start": 7,
    },
    {
        "id": "korquad_sample_002",
        "context": "내일 부산으로 출장 간다.",
        "question": "어디로 가나요?",
        "answer_text": "부산",
        "answer_start": 3,
    },
    {
        "id": "korquad_sample_003",
        "context": "학생이 도서관에서 책을 읽고 있다.",
        "question": "어디에서 책을 읽나요?",
        "answer_text": "도서관",
        "answer_start": 5,
    },
    {
        "id": "korquad_sample_004",
        "context": "버스를 타고 학교에 갔어요.",
        "question": "어떤 수단으로 갔나요?",
        "answer_text": "버스",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_005",
        "context": "공부를 해서 시험에 합격했다.",
        "question": "무엇을 했나요?",
        "answer_text": "공부를",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_006",
        "context": "오늘 날씨가 좋아서 산책했다.",
        "question": "왜 산책했나요?",
        "answer_text": "날씨가",
        "answer_start": 2,
    },
    {
        "id": "korquad_sample_007",
        "context": "만약 비가 오면 우산을 쓴다.",
        "question": "무엇을 쓰나요?",
        "answer_text": "우산을",
        "answer_start": 7,
    },
    {
        "id": "korquad_sample_008",
        "context": "따라서 프로젝트는 성공했다.",
        "question": "결과는 무엇인가요?",
        "answer_text": "성공했다",
        "answer_start": 6,
    },
    {
        "id": "korquad_sample_009",
        "context": "김영희가 병원에서 간호를 하고 있다.",
        "question": "누가 간호를 하나요?",
        "answer_text": "김영희",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_010",
        "context": "지하철 역에서 친구를 만났다.",
        "question": "어디에서 친구를 만났나요?",
        "answer_text": "지하철 역",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_011",
        "context": "컴퓨터로 보고서를 작성했다.",
        "question": "어떤 수단으로 작성했나요?",
        "answer_text": "컴퓨터",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_012",
        "context": "운동을 해서 건강해졌다.",
        "question": "무엇을 했나요?",
        "answer_text": "운동을",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_013",
        "context": "책상 위에 책이 놓여 있다.",
        "question": "무엇이 놓여 있나요?",
        "answer_text": "책",
        "answer_start": 5,
    },
    {
        "id": "korquad_sample_014",
        "context": "아침에 커피를 마셨다.",
        "question": "언제 커피를 마셨나요?",
        "answer_text": "아침에",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_015",
        "context": "비가 와서 외출을 취소했다.",
        "question": "왜 외출을 취소했나요?",
        "answer_text": "비가",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_016",
        "context": "공원에서 산책을 즐겼다.",
        "question": "어디에서 산책을 즐겼나요?",
        "answer_text": "공원에서",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_017",
        "context": "새로운 휴대폰을 샀다.",
        "question": "무엇을 샀나요?",
        "answer_text": "휴대폰을",
        "answer_start": 4,
    },
    {
        "id": "korquad_sample_018",
        "context": "영화를 보러 극장에 갔다.",
        "question": "어디로 갔나요?",
        "answer_text": "극장에",
        "answer_start": 6,
    },
    {
        "id": "korquad_sample_019",
        "context": "편지를 썼다.",
        "question": "무엇을 썼나요?",
        "answer_text": "편지를",
        "answer_start": 0,
    },
    {
        "id": "korquad_sample_020",
        "context": "결과적으로 매출이 증가했다.",
        "question": "결과는 무엇인가요?",
        "answer_text": "매출이",
        "answer_start": 4,
    },
]


def qa_f1(pred: str, gold: str) -> float:
    pred_tokens = pred.split()
    gold_tokens = gold.split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> bool:
    return pred.strip() == gold.strip()


def evaluate_korquad_samples(model, strategy, samples, device="cpu"):
    """
    축약 KorQuAD 샘플로 QA span 헤드 + 규칙 추출기 하이브리드 평가.
    """
    latencies = []
    em_count = 0
    f1_scores = []
    predictions = []

    for s in samples:
        start = time.perf_counter()
        pred_result = strategy.predict_qa(s["context"], s["question"])
        pred_answer = pred_result.label  # HybridPrediction에서 라벨 추출
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        gold = s["answer_text"]
        em = exact_match(pred_answer, gold)
        f1 = qa_f1(pred_answer, gold)

        if em:
            em_count += 1
        f1_scores.append(f1)

        predictions.append(
            {
                "id": s["id"],
                "question": s["question"],
                "context": s["context"],
                "gold": gold,
                "pred": pred_answer,
                "exact_match": em,
                "f1": f1,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    em = em_count / len(samples) if samples else 0.0
    f1 = statistics.mean(f1_scores) if f1_scores else 0.0
    avg_latency = statistics.mean(latencies) if latencies else 0.0

    return {
        "total_samples": len(samples),
        "exact_match": round(em, 4),
        "f1_qa": round(f1, 4),
        "avg_latency_ms": round(avg_latency, 3),
        "predictions": predictions,
    }


def main():
    print("=" * 60)
    print("KorQuAD QA 평가 (축약 샘플)")
    print("=" * 60)

    config_loader = ConfigLoader(
        config_path="config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    reasoner = LogicalReasoner()
    strategy = HybridStrategy(model, reasoner)

    # 사전 학습 모델 로드 (있는 경우)
    pretrained_paths = [
        Path("models/korean_encoder_multitask.pt"),
        Path("models/korean_encoder_nli.pt"),
        Path("models/korean_encoder_nsmc.pt"),
    ]
    loaded = False
    for p in pretrained_paths:
        if p.exists():
            ckpt = torch.load(p, map_location="cpu")
            if "encoder" in ckpt:
                encoder_state = model.encoder.state_dict()
                filtered = {
                    k: v
                    for k, v in ckpt["encoder"].items()
                    if k in encoder_state and encoder_state[k].shape == v.shape
                }
                model.encoder.load_state_dict(filtered, strict=False)
                print(
                    f"인코더 가중치 로드: {len(filtered)}/{len(ckpt['encoder'])} 키 "
                    f"(형태 불일치 키는 스킵)"
                )
                loaded = True
            if "nli_head" in ckpt:
                nli_state = model.nli_head.state_dict()
                filtered = {
                    k: v
                    for k, v in ckpt["nli_head"].items()
                    if k in nli_state and nli_state[k].shape == v.shape
                }
                model.nli_head.load_state_dict(filtered, strict=False)
                print(f"NLI 헤드 가중치 로드: {len(filtered)}/{len(ckpt['nli_head'])} 키")
                loaded = True
            break
    if not loaded:
        print("사전 학습 가중치를 찾을 수 없습니다. 랜덤 초기화로 평가합니다.")

    model.eval()

    result = evaluate_korquad_samples(model, strategy, KORQUAD_SAMPLES)

    print(f"\n총 샘플: {result['total_samples']}개")
    print(f"Exact Match: {result['exact_match']:.4f}")
    print(f"F1 QA: {result['f1_qa']:.4f}")
    print(f"평균 지연: {result['avg_latency_ms']}ms")

    print("\n-- 예측 상세 (최대 10개) --")
    for p in result["predictions"][:10]:
        status = "O" if p["exact_match"] else "X"
        print(
            f"  [{status}] Q: {p['question']}"
            f"\n       금정답: {p['gold']} | 예측: {p['pred']} | F1: {p['f1']:.3f}"
        )

    # 결과 저장
    results_dir = Path("data/evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / "korquad_sample_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {result_path}")

    print("\n" + "=" * 60)
    print("KorQuAD QA 평가 완료")
    print("=" * 60)


if __name__ == "__main__":
    main()
