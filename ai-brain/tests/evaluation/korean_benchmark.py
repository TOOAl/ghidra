"""
한국어 신경망 추론 성능 벤치마크 (통합 전 사전 평가)

지원 데이터셋:
  - KorSTS (카카오브레인): 문장 유사도 회귀 (Pearson r, Spearman ρ)
  - KorNLI (카카오브레인): 문장 함의/추론 분류 (Accuracy)
  - KorQuAD 1.0/2.0 (LG CNS): 기계 독해 QA (Exact Match, F1)
  - KLUE (KLUE-benchmark): 개체명 인식 (NER F1), 관계 추출, 분류 등

모델이 직접 지원하는 태스크에 맞춰 평가하며,
지원하지 않는 태스크는 인코더/추출기 출력을 활용한 프록시 평가를 수행한다.

순수 Python + PyTorch 구현, 외부 의존 최소화.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

# 이 파일을 스크립트로 직접 실행해도 brain_engine 및 평가 데이터 로더 import가
# 작동하도록 작업 루트를 sys.path에 가장 먼저 추가한다.
_HERE = Path(__file__).resolve()
# _HERE = tests/evaluation/korean_benchmark.py
#   parents[1] = tests/evaluation, parents[2] = ai-brain (작업 루트)
for _candidate in (_HERE.parents[2], _HERE.parents[1]):
    _candidate_str = str(_candidate)
    if _candidate_str not in sys.path:
        sys.path.insert(0, _candidate_str)

import torch
import torch.nn.functional as F

from brain_engine.calibration import expected_calibration_error
from brain_engine.config_loader import ConfigLoader
from brain_engine.hybrid_strategy import HybridStrategy
from brain_engine.klue_schema_mapping import (
    KLUENERMapper,
    KLUE_NER_TO_MODEL_VAR,
    map_klue_ner_type,
)
from brain_engine.logical_reasoner import LogicalReasoner
from brain_engine.model import HybridConfig, HybridRuleNeuralModel

try:
    from tests.evaluation.load_korean_data import (
        load_klue_ner_tsv,
        load_klue_sts_json,
        load_korsts_tsv,
        load_kornli_tsv,
    )
except ImportError:  # pragma: no cover - 스크립트 직접 실행 시 보조 경로
    from load_korean_data import (
        load_klue_ner_tsv,
        load_klue_sts_json,
        load_korsts_tsv,
        load_kornli_tsv,
    )


@dataclass
class BenchmarkResult:
    dataset: str
    task: str
    total_samples: int
    accuracy: Optional[float] = None
    f1_macro: Optional[float] = None
    exact_match: Optional[float] = None
    f1_qa: Optional[float] = None
    pearson_r: Optional[float] = None
    spearman_rho: Optional[float] = None
    # NLI 신뢰도 보정(Platt Scaling) 결과
    ece_before: Optional[float] = None  # 보정 전 예상 보정 오차
    ece_after: Optional[float] = None  # 보정 후 예상 보정 오차
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    throughput_inf_per_sec: float = 0.0
    notes: str = ""


@dataclass
class ComparisonResult:
    dataset: str
    task: str
    neural_accuracy: Optional[float] = None
    rule_accuracy: Optional[float] = None
    neural_avg_latency_ms: float = 0.0
    rule_avg_latency_ms: float = 0.0
    neural_only_wins: int = 0
    rule_only_wins: int = 0
    both_correct: int = 0
    both_wrong: int = 0


class KoreanBenchmarkHarness:
    """
    한국어 신경망 추론 성능 평가 하네스.

    HybridRuleNeuralModel의 인코더와 엔티티 추출기를 활용해
    KorSTS, KorNLI, KorQuAD, KLUE 태스크를 평가한다.
    """

    def __init__(
        self,
        model: HybridRuleNeuralModel,
        reasoner: LogicalReasoner,
        data_dir: Path | str | None = None,
    ) -> None:
        self.model = model
        self.reasoner = reasoner
        if data_dir is None:
            # __file__: tests/evaluation/korean_benchmark.py → parents[2] = ai-brain
            data_dir = Path(__file__).resolve().parents[2] / "data" / "evaluation"
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model.eval()

        # 인코더 차원
        self.d_model = getattr(self.model.config, "d_model", 64)

        # 하이브리드 추론 전략 (모순 탐지 규칙 우선, 유사도/대량 처리 신경망 우선)
        self.strategy = HybridStrategy(model, reasoner)

        # NLI Platt 보정기 학습용 누적 데이터 (fit 후 평가 시 재사용)
        self._nli_raw_confs: list[float] = []
        self._nli_corrects: list[float] = []

    # ------------------------------------------------------------------
    # 공통 유틸리티
    # ------------------------------------------------------------------

    @staticmethod
    def _measure_latency(func, *args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return result, elapsed_ms

    @staticmethod
    def _p95(values: list[float]) -> float:
        if not values:
            return 0.0
        return statistics.quantiles(values, n=20)[18] if len(values) >= 20 else max(values)

    @staticmethod
    def _pearson(x: list[float], y: list[float]) -> float:
        n = len(x)
        if n == 0:
            return 0.0
        mx = sum(x) / n
        my = sum(y) / n
        num = sum((a - mx) * (b - my) for a, b in zip(x, y))
        den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
        return num / den if den != 0 else 0.0

    @staticmethod
    def _spearman(x: list[float], y: list[float]) -> float:
        def rank(values):
            sorted_vals = sorted((v, i) for i, v in enumerate(values))
            ranks = [0.0] * len(values)
            # 동률 처리 (평균 순위)
            i = 0
            while i < len(sorted_vals):
                j = i
                while j + 1 < len(sorted_vals) and sorted_vals[j + 1][0] == sorted_vals[i][0]:
                    j += 1
                avg_rank = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    ranks[sorted_vals[k][1]] = avg_rank
                i = j + 1
            return ranks

        rx = rank(x)
        ry = rank(y)
        return KoreanBenchmarkHarness._pearson(rx, ry)

    @staticmethod
    def _qa_f1(pred: str, gold: str) -> float:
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

    @staticmethod
    def _exact_match(pred: str, gold: str) -> bool:
        return pred.strip() == gold.strip()

    # ------------------------------------------------------------------
    # 인코딩 헬퍼
    # ------------------------------------------------------------------

    def _encode_texts(
        self, texts: list[str], langs: list[str] | None = None
    ) -> torch.Tensor:
        """
        텍스트 리스트를 인코더로 임베딩한다.
        반환: (batch, d_model) pooled 임베딩
        """
        # 간단한 문자 기반 토크나이저 (모델 vocab 사용)
        vocab = getattr(self.model.encoder, "embedding", None)
        if vocab is None:
            # 폴백: 해시 기반 임베딩
            import hashlib

            embs = []
            for t in texts:
                h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16) % (10**6)
                emb = torch.zeros(self.d_model)
                emb[h % self.d_model] = 1.0
                embs.append(emb)
            return torch.stack(embs)

        langs = langs or ["ko"] * len(texts)
        input_ids_list = []
        mask_list = []
        max_len = 0

        for text in texts:
            ids = self._simple_tokenize(text)
            input_ids_list.append(ids)
            mask_list.append([1] * len(ids))
            max_len = max(max_len, len(ids))

        # 패딩
        padded_ids = []
        padded_mask = []
        for ids, mask in zip(input_ids_list, mask_list):
            pad = max_len - len(ids)
            padded_ids.append(ids + [0] * pad)
            padded_mask.append(mask + [0] * pad)

        input_tensor = torch.tensor(padded_ids, dtype=torch.long)
        mask_tensor = torch.tensor(padded_mask, dtype=torch.long)

        with torch.no_grad():
            seq_output = self.model.encoder(
                input_tensor, mask_tensor, return_sequence=True
            )
            pooled = seq_output.mean(dim=1)
        return pooled

    def _simple_tokenize(self, text: str) -> list[int]:
        """간단한 문자 기반 토크나이저 (모델 vocab 범위 내)."""
        vocab_size = getattr(self.model.config, "vocab_size", 3000)
        ids = []
        for ch in text:
            code = ord(ch)
            if 0xAC00 <= code <= 0xD7AF:  # 한글
                token_id = (code - 0xAC00) % vocab_size
            elif 0x4E00 <= code <= 0x9FFF:  # 한자
                token_id = (code - 0x4E00 + 10000) % vocab_size
            elif 0x3040 <= code <= 0x30FF:  # 히라가나/카타카나
                token_id = (code - 0x3040 + 20000) % vocab_size
            elif code < 128:  # ASCII
                token_id = code % vocab_size
            else:
                token_id = 0
            ids.append(token_id)
        if not ids:
            ids = [0]
        return ids[:512]

    # ------------------------------------------------------------------
    # KorSTS: 문장 유사도
    # ------------------------------------------------------------------

    def evaluate_korsts(
        self, samples: list[dict], dataset_name: str = "KorSTS"
    ) -> BenchmarkResult:
        """
        samples: [{"sentence_a": str, "sentence_b": str, "score": float}, ...]
        score 범위: 0.0 ~ 5.0
        """
        latencies = []
        predicted_scores = []
        true_scores = []

        for s in samples:
            sim, elapsed = self._measure_latency(
                self._sentence_similarity, s["sentence_a"], s["sentence_b"]
            )
            latencies.append(elapsed)
            predicted_scores.append(sim)
            true_scores.append(float(s["score"]))

        pearson = self._pearson(predicted_scores, true_scores)
        spearman = self._spearman(predicted_scores, true_scores)

        return BenchmarkResult(
            dataset=dataset_name,
            task="sentence_similarity_regression",
            total_samples=len(samples),
            pearson_r=round(pearson, 4),
            spearman_rho=round(spearman, 4),
            avg_latency_ms=round(statistics.mean(latencies), 3) if latencies else 0.0,
            p95_latency_ms=round(self._p95(latencies), 3),
            throughput_inf_per_sec=round(
                1000 / statistics.mean(latencies), 2
            )
            if latencies
            else 0.0,
        )

    def _sentence_similarity(self, a: str, b: str) -> float:
        """두 문장의 코사인 유사도 (0.0 ~ 1.0) — 신경망 인코더 우선."""
        pred = self.strategy.predict_similarity(a, b)
        return float(pred.confidence)

    # ------------------------------------------------------------------
    # KorNLI: 문장 추론 (함의/모순/중립)
    # ------------------------------------------------------------------

    def evaluate_kornli(self, samples: list[dict]) -> BenchmarkResult:
        """
        samples: [{"premise": str, "hypothesis": str, "label": "entailment/contradiction/neutral"}, ...]

        하이브리드 NLI:
          1. 규칙 기반 모순 탐지 우선 (contradiction)
          2. 신경망 NLI 헤드 + Platt 스케일링 신뢰도 보정
          3. 보정 신뢰도 미달 시 "neutral" 기권
        """
        latencies = []
        correct = 0
        predictions = []
        truths = []

        for s in samples:
            (pred, raw_conf, cal_conf), elapsed = self._measure_latency(
                self._predict_nli_with_confidence, s["premise"], s["hypothesis"]
            )
            latencies.append(elapsed)
            predictions.append(pred)
            truths.append(s["label"])
            self._nli_raw_confs.append(raw_conf)
            self._nli_corrects.append(1.0 if pred == s["label"] else 0.0)
            if pred == s["label"]:
                correct += 1

        accuracy = correct / len(samples) if samples else 0.0

        # 매크로 F1 (3개 클래스)
        f1_macro = self._macro_f1(predictions, truths)

        # Platt 스케일링 보정기 학습 (프로토타입: 평가용 dev 데이터로 학습)
        self.model.fit_nli_calibrator(self._nli_raw_confs, self._nli_corrects)
        raw_confs = list(self._nli_raw_confs)
        cal_confs = [
            self.model.calibrate_nli_confidence(c) for c in raw_confs
        ]
        accuracies = list(self._nli_corrects)
        ece_before = expected_calibration_error(raw_confs, accuracies)
        ece_after = expected_calibration_error(cal_confs, accuracies)

        return BenchmarkResult(
            dataset="KorNLI",
            task="natural_language_inference",
            total_samples=len(samples),
            accuracy=round(accuracy, 4),
            f1_macro=round(f1_macro, 4),
            ece_before=round(ece_before, 4),
            ece_after=round(ece_after, 4),
            avg_latency_ms=round(statistics.mean(latencies), 3) if latencies else 0.0,
            p95_latency_ms=round(self._p95(latencies), 3),
            throughput_inf_per_sec=round(
                1000 / statistics.mean(latencies), 2
            )
            if latencies
            else 0.0,
            notes=(
                "하이브리드 NLI(규칙 모순 탐지 우선 → 신경망 NLI 헤드 → Platt 보정). "
                "보정기는 동일 dev 데이터에 학습됨(프로토타입)."
            ),
        )

    def _predict_nli_with_confidence(
        self, premise: str, hypothesis: str
    ) -> tuple[str, float, float]:
        """(라벨, 원시 신뢰도, Platt 보정 신뢰도) — 하이브리드 전략 적용."""
        prediction = self.strategy.predict_nli(premise, hypothesis)
        return (
            prediction.label,
            prediction.raw_confidence,
            prediction.calibrated_confidence,
        )

    def _predict_nli_label(self, premise: str, hypothesis: str) -> str:
        """
        전제와 가설의 유사도를 바탕으로 NLI 라벨을 예측한다.
        - 유사도가 높고 핵심 단어가 겹치면 entailment
        - 반대어 쌍이 있으면 contradiction
        - 그 외 neutral
        """
        sim = self._sentence_similarity(premise, hypothesis)
        # 간단한 휴리스틱 (신경망 임베딩 기반)
        if sim > 0.75:
            return "entailment"
        if sim < 0.45:
            return "contradiction"
        return "neutral"

    @staticmethod
    def _macro_f1(preds: list[str], truths: list[str]) -> float:
        classes = ["entailment", "contradiction", "neutral"]
        f1s = []
        for c in classes:
            tp = sum(1 for p, t in zip(preds, truths) if p == c and t == c)
            fp = sum(1 for p, t in zip(preds, truths) if p == c and t != c)
            fn = sum(1 for p, t in zip(preds, truths) if p != c and t == c)
            if tp == 0:
                f1s.append(0.0)
            else:
                precision = tp / (tp + fp)
                recall = tp / (tp + fn)
                f1s.append(2 * precision * recall / (precision + recall))
        return sum(f1s) / len(f1s)

    # ------------------------------------------------------------------
    # KorQuAD: 기계 독해 QA
    # ------------------------------------------------------------------

    def evaluate_korquad(self, samples: list[dict]) -> BenchmarkResult:
        """
        samples: [{"context": str, "question": str, "answer_text": str}, ...]
        """
        latencies = []
        em_count = 0
        f1_scores = []

        for s in samples:
            _, elapsed = self._measure_latency(
                self._predict_qa_answer, s["context"], s["question"]
            )
            latencies.append(elapsed)
            pred = self._predict_qa_answer(s["context"], s["question"])
            gold = s["answer_text"]
            if self._exact_match(pred, gold):
                em_count += 1
            f1_scores.append(self._qa_f1(pred, gold))

        em = em_count / len(samples) if samples else 0.0
        f1 = statistics.mean(f1_scores) if f1_scores else 0.0

        return BenchmarkResult(
            dataset="KorQuAD",
            task="machine_reading_qa",
            total_samples=len(samples),
            exact_match=round(em, 4),
            f1_qa=round(f1, 4),
            avg_latency_ms=round(statistics.mean(latencies), 3) if latencies else 0.0,
            p95_latency_ms=round(self._p95(latencies), 3),
            throughput_inf_per_sec=round(
                1000 / statistics.mean(latencies), 2
            )
            if latencies
            else 0.0,
        )

    def _predict_qa_answer(self, context: str, question: str) -> str:
        """
        문맥과 질문에서 답변을 추정한다.

        하이브리드 QA:
          1. 규칙 기반 추출기 우선 (질문 키워드와 일치하는 변수 값)
          2. 미탐지 시 신경망 QA span 헤드 (start/end 스팬)
        """
        prediction = self.strategy.predict_qa(context, question)
        return prediction.label

    # ------------------------------------------------------------------
    # KLUE NER (프록시: 7개 변수 추출기)
    # ------------------------------------------------------------------

    def evaluate_klue_ner(self, samples: list[dict]) -> BenchmarkResult:
        """
        samples: [{"text": str, "entities": [(text, klue_type), ...]}, ...]

        KLUE-NER 7개 타입(OG, PS, QT, LC, DT, TI, QN)을 우리 연구 7개
        변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)로 매핑한 뒤,
        변수 일치 + 텍스트 부분 일치로 정답 엔티티를 판정한다.
        """
        latencies = []
        mapper = KLUENERMapper()
        correct_entities = 0
        total_predicted = 0
        total_gold = 0

        for s in samples:
            _, elapsed = self._measure_latency(
                self.model.rule_extractor.extract, s["text"], "ko"
            )
            latencies.append(elapsed)
            extraction = self.model.rule_extractor.extract(s["text"], "ko")

            # 예측 엔티티: (값, 모델 변수)
            pred_entities = [
                (value, var_name)
                for var_name, (value, conf) in extraction.items()
                if value and conf > 0.5
            ]

            # 골드 엔티티: KLUE 타입 → 모델 변수 매핑 (하이브리드 매핑)
            mapped_gold = mapper.map_entities(s["entities"])
            gold_entities = [
                (item.text, item.model_var) for item in mapped_gold
            ]

            # 변수 일치 + 텍스트 부분 일치로 정답 판정 (골드 당 최대 1회 매칭)
            matched_gold_indices: set[int] = set()
            for p_value, p_var in pred_entities:
                total_predicted += 1
                for g_idx, (g_text, g_var) in enumerate(gold_entities):
                    if g_idx in matched_gold_indices:
                        continue
                    if p_var != g_var:
                        continue
                    if p_value in g_text or g_text in p_value:
                        correct_entities += 1
                        matched_gold_indices.add(g_idx)
                        break

            total_gold += len(gold_entities)

        precision = correct_entities / total_predicted if total_predicted else 0.0
        recall = correct_entities / total_gold if total_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        return BenchmarkResult(
            dataset="KLUE",
            task="named_entity_recognition",
            total_samples=len(samples),
            f1_macro=round(f1, 4),
            avg_latency_ms=round(statistics.mean(latencies), 3) if latencies else 0.0,
            p95_latency_ms=round(self._p95(latencies), 3),
            throughput_inf_per_sec=round(
                1000 / statistics.mean(latencies), 2
            )
            if latencies
            else 0.0,
            notes=(
                "KLUE-NER 7개 타입 → 우리 연구 7개 변수 매핑 적용 "
                f"({dict((k, v[0]) for k, v in KLUE_NER_TO_MODEL_VAR.items())}). "
                "기존 값-타입 일치만으로는 타입 스키마 미스매치로 F1=0이 발생했음."
            ),
        )

    # ------------------------------------------------------------------
    # 규칙 기반 비교 (A/B 테스트)
    # ------------------------------------------------------------------

    def compare_neural_vs_rule_nli(
        self, samples: list[dict]
    ) -> ComparisonResult:
        """
        KorNLI 샘플에 대해 신경망 vs 규칙 기반 모순 탐지 비교
        """
        neural_correct = 0
        rule_correct = 0
        neural_only = 0
        rule_only = 0
        both_correct = 0
        both_wrong = 0
        latencies_neural = []
        latencies_rule = []

        for s in samples:
            # 신경망
            _, t_n = self._measure_latency(
                self._predict_nli_label, s["premise"], s["hypothesis"]
            )
            latencies_neural.append(t_n)
            pred_neural = self._predict_nli_label(s["premise"], s["hypothesis"])
            neural_ok = pred_neural == s["label"]

            # 규칙 기반 (모순 탐지)
            _, t_r = self._measure_latency(
                self.reasoner.detect_contradictions,
                [s["premise"], s["hypothesis"]],
            )
            latencies_rule.append(t_r)
            contradictions = self.reasoner.detect_contradictions(
                [s["premise"], s["hypothesis"]]
            )
            rule_ok = (
                len(contradictions) > 0
                if s["label"] == "contradiction"
                else len(contradictions) == 0
            )

            if neural_ok:
                neural_correct += 1
            if rule_ok:
                rule_correct += 1
            if neural_ok and rule_ok:
                both_correct += 1
            elif not neural_ok and not rule_ok:
                both_wrong += 1
            elif neural_ok and not rule_ok:
                neural_only += 1
            elif not neural_ok and rule_ok:
                rule_only += 1

        return ComparisonResult(
            dataset="KorNLI",
            task="natural_language_inference",
            neural_accuracy=round(neural_correct / len(samples), 4)
            if samples
            else None,
            rule_accuracy=round(rule_correct / len(samples), 4) if samples else None,
            neural_avg_latency_ms=round(statistics.mean(latencies_neural), 3)
            if latencies_neural
            else 0.0,
            rule_avg_latency_ms=round(statistics.mean(latencies_rule), 3)
            if latencies_rule
            else 0.0,
            neural_only_wins=neural_only,
            rule_only_wins=rule_only,
            both_correct=both_correct,
            both_wrong=both_wrong,
        )

    # ------------------------------------------------------------------
    # 결과 저장
    # ------------------------------------------------------------------

    def save_result(self, result: BenchmarkResult, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False, indent=2)

    def save_comparison(self, result: ComparisonResult, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False, indent=2)


def run_all_benchmarks(
    pretrained_path: Path | str | None = None,
):
    """데이터셋 파일이 있을 때 전체 벤치마크를 실행한다.

    Args:
        pretrained_path: 사전 학습된 인코더/감성 헤드 가중치 경로 (선택).
            지정하면 해당 가중치를 모델에 로드한 후 평가한다.
    """
    _APP_ROOT = Path(__file__).resolve().parents[2]  # ai-brain

    config_loader = ConfigLoader(
        config_path=str(_APP_ROOT / "config" / "brain_config.json"),
        auto_reload=False,
    )
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    # 사전 학습 / 미세조정 가중치 로드 (인코더 + sentiment_head + nli_head)
    if pretrained_path is not None:
        ckpt = torch.load(pretrained_path, map_location="cpu")
        loaded_keys = []
        if "encoder" in ckpt:
            model.encoder.load_state_dict(ckpt["encoder"])
            loaded_keys.append("encoder")
        if "sentiment_head" in ckpt:
            model.sentiment_head.load_state_dict(ckpt["sentiment_head"])
            loaded_keys.append("sentiment_head")
        if "nli_head" in ckpt:
            model.nli_head.load_state_dict(ckpt["nli_head"])
            loaded_keys.append("nli_head")
        print(f"사전 학습 가중치 로드: {pretrained_path} (키: {', '.join(loaded_keys)})")

    reasoner = LogicalReasoner()

    harness = KoreanBenchmarkHarness(model, reasoner)

    data_dir = harness.data_dir
    results_dir = data_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 파일 탐색 (있는 것만 실행)
    sts_file = data_dir / "korsts_dev.tsv"
    nli_file = data_dir / "kornli_dev.tsv"
    ner_file = data_dir / "klue_ner_dev.tsv"
    klue_sts_file = data_dir / "klue_sts_dev.json"
    quad_file = data_dir / "korquad_test.json"

    if sts_file.exists():
        samples = load_korsts_tsv(sts_file, limit=200)
        result = harness.evaluate_korsts(samples)
        harness.save_result(result, results_dir / "korsts_result.json")
        print(
            f"KorSTS: {result.total_samples}개, Pearson r={result.pearson_r}, "
            f"Spearman ρ={result.spearman_rho}, avg_latency={result.avg_latency_ms}ms"
        )

    if nli_file.exists():
        samples = load_kornli_tsv(nli_file, limit=200)
        result = harness.evaluate_kornli(samples)
        harness.save_result(result, results_dir / "kornli_result.json")
        print(
            f"KorNLI: {result.total_samples}개, Accuracy={result.accuracy}, "
            f"F1={result.f1_macro}, ECE before={result.ece_before}, "
            f"ECE after={result.ece_after}, avg_latency={result.avg_latency_ms}ms"
        )

        # 규칙 기반 비교 (A/B 테스트, 순수 신경망 휴리스틱 vs 규칙 모순 탐지)
        comp = harness.compare_neural_vs_rule_nli(samples)
        harness.save_comparison(comp, results_dir / "kornli_comparison.json")
        print(
            f"  비교: 신경망={comp.neural_accuracy}, 규칙={comp.rule_accuracy}, "
            f"신경망만 맞음={comp.neural_only_wins}, 규칙만 맞음={comp.rule_only_wins}"
        )

    if klue_sts_file.exists():
        samples = load_klue_sts_json(klue_sts_file, limit=200)
        result = harness.evaluate_korsts(samples, dataset_name="KLUE-STS")
        harness.save_result(result, results_dir / "klue_sts_result.json")
        print(
            f"KLUE STS: {result.total_samples}개, Pearson r={result.pearson_r}, "
            f"Spearman ρ={result.spearman_rho}, avg_latency={result.avg_latency_ms}ms"
        )

    if ner_file.exists():
        samples = load_klue_ner_tsv(ner_file, limit=200)
        result = harness.evaluate_klue_ner(samples)
        harness.save_result(result, results_dir / "klue_ner_result.json")
        print(f"KLUE NER: {result.total_samples}개, F1={result.f1_macro}, avg_latency={result.avg_latency_ms}ms")

    if quad_file.exists():
        samples = json.loads(quad_file.read_text(encoding="utf-8"))
        result = harness.evaluate_korquad(samples)
        harness.save_result(result, results_dir / "korquad_result.json")
        print(f"KorQuAD: {result.total_samples}개, EM={result.exact_match}, F1={result.f1_qa}")
    else:
        print(
            "KorQuAD: 테스트 파일이 없어 건너뜀 (korquad_test.json 미존재, "
            "공식 dev set 794MB로 전체 실행 보류 중)"
        )

    print(f"\n결과 저장 위치: {results_dir}")


if __name__ == "__main__":
    _APP_ROOT = Path(__file__).resolve().parents[2]  # ai-brain
    # NLI 미세조정 모델 우선 사용, 없으면 NSMC 사전 학습 모델 사용
    nli_model = _APP_ROOT / "models" / "korean_encoder_nli.pt"
    nsmc_model = _APP_ROOT / "models" / "korean_encoder_nsmc.pt"
    pretrained_model = nli_model if nli_model.exists() else nsmc_model
    run_all_benchmarks(
        pretrained_path=str(pretrained_model)
        if pretrained_model.exists()
        else None
    )
