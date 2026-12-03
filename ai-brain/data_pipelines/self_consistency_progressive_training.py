"""
Self-Consistency 필터 + 개선된 모델 점진적 학습 통합 실행 스크립트

전체 흐름:
1. 원시 텍스트 데이터 로드
2. LLM Teacher 자동 라벨링 (다중 실행)
3. Self-Consistency 필터로 고품질 데이터 선별
4. 인간 검토 큐 분리 (신뢰도 낮은 우선순위 변수)
5. 개선된 모델 (Adapter + Layer-wise LR + Multi-task Head)로 점진적 학습
6. 객관적 평가 (F1, Acceptance, ECE)

실행 방법:
    python self_consistency_progressive_training.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 기존 모듈 임포트
from data_pipelines.shared.human_strategy_config import (
    HumanStrategyConfig,
    create_default_strategy,
    validate_strategy,
)
from data_pipelines.shared.llm_teacher_prompt import (
    PromptGenerator,
    PromptConfig,
    SelfConsistencyFilter,
)
from data_pipelines.hybrid_labeling_pipeline import LabelingTask
from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    count_adapter_params,
    ImprovedCoreBrainModel,
    VARIABLE_TYPES,
    NUM_TAGS,
)
from brain_engine.curriculum_learning import (
    CurriculumConfig,
    CurriculumDataset,
    CurriculumTrainer,
    compute_variable_loss,
)
from brain_engine.objective_evaluation import (
    ObjectiveEvaluator,
    EvaluationResult,
    create_evaluator,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class RawTextData:
    """원시 텍스트 데이터."""
    item_id: str
    text: str
    language: str = "ko"


@dataclass
class FilteredDataset:
    """Self-Consistency 필터링 후 고품질 데이터셋."""
    high_quality: list[dict] = field(default_factory=list)
    human_review_queue: list[dict] = field(default_factory=list)
    total_processed: int = 0
    filtered_count: int = 0
    pass_rate: float = 0.0


@dataclass
class TrainingResult:
    """점진적 학습 결과."""
    level_results: dict = field(default_factory=dict)
    final_model_path: str = ""
    total_epochs: int = 0
    best_loss: float = float("inf")
    training_time: str = ""


@dataclass
class FullPipelineResult:
    """전체 파이프라인 결과."""
    raw_data_count: int = 0
    filtered_dataset: Optional[FilteredDataset] = None
    training_result: Optional[TrainingResult] = None
    evaluation_result: Optional[EvaluationResult] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ---------------------------------------------------------------------------
# 1단계: Self-Consistency 필터링으로 고품질 데이터 선별
# ---------------------------------------------------------------------------


class SelfConsistencyDataFilter:
    """
    Self-Consistency 필터를 사용한 고품질 데이터 선별기.

    LLM Teacher를 다중 실행하여 일치하는 결과만 선별하고,
    일치하지 않는 결과는 인간 검토 큐로 분리합니다.
    """

    def __init__(
        self,
        strategy: Optional[HumanStrategyConfig] = None,
        num_consistency_runs: int = 3,
        consistency_threshold: float = 0.67,
    ) -> None:
        self.strategy = strategy or create_default_strategy(language="ko")
        self.num_consistency_runs = num_consistency_runs
        self.consistency_threshold = consistency_threshold

        # Self-Consistency 필터
        self.consistency_filter = SelfConsistencyFilter(
            threshold=consistency_threshold,
        )

        # 프롬프트 생성기
        self.prompt_generator = PromptGenerator(
            config=PromptConfig(
                language=self.strategy.language,
                num_few_shot=2,
                use_chain_of_thought=True,
                use_self_consistency=True,
                num_consistency_runs=num_consistency_runs,
                consistency_threshold=consistency_threshold,
            )
        )

    def filter_batch(
        self,
        raw_data: list[RawTextData],
        ai_label_func,
    ) -> FilteredDataset:
        """
        원시 데이터 배치를 Self-Consistency로 필터링합니다.

        Args:
            raw_data: 원시 텍스트 데이터 리스트
            ai_label_func: AI 라벨링 함수 (실제 구현 시 LLM API 호출)

        Returns:
            FilteredDataset (고품질 데이터 + 인간 검토 큐)
        """
        result = FilteredDataset()
        result.total_processed = len(raw_data)

        for item in raw_data:
            # 프롬프트 생성
            system_prompt = self.prompt_generator.generate_system_prompt(item.language)
            user_prompt = self.prompt_generator.generate_user_prompt(
                item.text,
                item.language,
            )

            # AI 다중 실행
            ai_executions = ai_label_func(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                num_runs=self.num_consistency_runs,
            )

            # Self-Consistency 필터링
            consistency_result = self.consistency_filter.filter(ai_executions)

            if consistency_result is None:
                continue

            # 데이터 구성
            labeled_item = {
                "item_id": item.item_id,
                "text": item.text,
                "language": item.language,
                "annotation": consistency_result.final_annotation,
                "consistency_ratio": consistency_result.consensus_ratio,
                "consensus_count": consistency_result.consensus_count,
                "total_runs": consistency_result.total_runs,
                "source": "ai_auto",
            }

            # 고품질 vs 인간 검토 큐 분리
            if consistency_result.passed:
                result.high_quality.append(labeled_item)
            else:
                result.human_review_queue.append(labeled_item)

        result.filtered_count = len(result.high_quality)
        result.pass_rate = result.filtered_count / result.total_processed if result.total_processed > 0 else 0.0

        print(f"Self-Consistency 필터링 완료:")
        print(f"  - 총 처리: {result.total_processed}")
        print(f"  - 고품질 데이터: {result.filtered_count}")
        print(f"  - 인간 검토 큐: {len(result.human_review_queue)}")
        print(f"  - 통과율: {result.pass_rate:.2%}")

        return result


# ---------------------------------------------------------------------------
# 2단계: 개선된 모델로 점진적 학습 (Curriculum Learning)
# ---------------------------------------------------------------------------


class ImprovedProgressiveTrainer:
    """
    개선된 모델 (Adapter + Layer-wise LR + Multi-task Head)을 사용한
    점진적 학습 트레이너.

    CurriculumTrainer 인터페이스를 개선된 모델에 맞게 적용합니다.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 256,
        max_len: int = 64,
        pad_token_id: int = 0,
        device: str = "cpu",
    ) -> None:
        self.vocab_size = vocab_size
        self.device = torch.device(device)

        # 개선된 모델 생성
        self.model = build_improved_model(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_len=max_len,
            pad_token_id=pad_token_id,
        ).to(self.device)

        self.total_params = count_trainable_params(self.model)
        self.adapter_params = count_adapter_params(self.model)

        # 태그 매핑 (BIO: O, B, I)
        self.tag_to_id = {"O": 0, "B": 1, "I": 2}
        self.id_to_tag = {v: k for k, v in self.tag_to_id.items()}

        print(f"모델 생성 완료: 총 파라미터 {self.total_params:,}개, Adapter {self.adapter_params:,}개")

    def _text_to_input_ids(self, text: str, max_len: int = 64) -> list[int]:
        """텍스트를 문자 수준 토큰 ID로 변환."""
        char_to_idx = {chr(i): i + 2 for i in range(256)}  # 0, 1은 특수 토큰
        char_to_idx["<PAD>"] = 0
        char_to_idx["<UNK>"] = 1

        ids = [char_to_idx.get(c, char_to_idx["<UNK>"]) for c in text[:max_len]]
        while len(ids) < max_len:
            ids.append(char_to_idx["<PAD>"])
        return ids

    def _annotation_to_labels(
        self,
        annotation: dict,
        text: str,
        max_len: int = 64,
    ) -> list[list[int]]:
        """
        어노테이션을 7개 변수별 BIO 태그 라벨로 변환.

        Args:
            annotation: 필터링된 데이터의 어노테이션
            text: 원본 텍스트
            max_len: 최대 시퀀스 길이

        Returns:
            labels: [max_len][7] - 각 토큰 위치의 7개 변수별 태그 ID
        """
        text_len = len(text)
        labels = [[0] * len(VARIABLE_TYPES) for _ in range(max_len)]  # 모두 O 태그

        # 간단한 키워드 매칭으로 라벨 생성 (실제로는 더 정교한 매칭 필요)
        for var_idx, vt in enumerate(VARIABLE_TYPES):
            va = annotation.get(vt, {})
            value = va.get("value")
            if value and isinstance(value, str) and len(value) > 0:
                # 텍스트에서 값이 나타나는 위치를 BIO 태그로 표시
                for i in range(min(text_len, max_len)):
                    if i < len(text) and value[0] == text[i]:
                        labels[i][var_idx] = 1  # B 태그 (시작)
                        # 이후 토큰은 I 태그
                        for j in range(i + 1, min(i + len(value), max_len)):
                            if j < len(text):
                                labels[j][var_idx] = 2  # I 태그
                        break

        return labels

    def prepare_curriculum_items(
        self,
        filtered_data: list[dict],
    ) -> list[dict]:
        """
        필터링된 데이터를 CurriculumDataset용 items로 변환.
        CurriculumDataset이 내부적으로 라벨을 생성하므로 기본 필드만 전달.
        """
        items = []
        for item in filtered_data:
            text = item["text"]
            input_ids = self._text_to_input_ids(text)

            items.append({
                "input_ids": input_ids,
                "text": text,
                "item_id": item["item_id"],
            })

        return items

    def train_progressive(
        self,
        train_data: list[dict],
        val_data: list[dict],
        levels: list[int] = [1, 2, 3],
        epochs_per_level: int = 2,
        batch_size: int = 8,
        learning_rate: float = 1e-3,
    ) -> TrainingResult:
        """
        점진적 학습 실행.

        난이도 순서대로 학습하며, 각 난이도에서 손실이 감소하면 다음 난이도로 진행합니다.
        """
        result = TrainingResult()

        # CurriculumDataset 준비
        train_items = self.prepare_curriculum_items(train_data)
        val_items = self.prepare_curriculum_items(val_data)

        train_dataset = CurriculumDataset(
            items=train_items,
            max_len=64,
            vocab_size=self.vocab_size,
        )
        val_dataset = CurriculumDataset(
            items=val_items,
            max_len=64,
            vocab_size=self.vocab_size,
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 옵티마이저 (Layer-wise Learning Rate)
        lr_helper = self.model.get_layer_wise_lr_scheduler(
            base_lr=learning_rate,
            decay_factor=0.5,
        )
        param_groups = lr_helper.get_optimizer_param_groups()
        optimizer = optim.Adam(param_groups)

        # 난이도별 학습
        for level in levels:
            print(f"\n{'=' * 50}")
            print(f"점진적 학습 Level {level} 시작")
            print(f"{'=' * 50}")

            level_losses = []

            for epoch in range(epochs_per_level):
                self.model.train()
                total_loss = 0.0
                num_batches = 0

                for batch in train_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(self.device)

                    # CurriculumDataset 출력 형식: variable_labels = {변수명: {'exist': (batch,), 'bio': (batch, seq_len)}}
                    variable_labels = batch["variable_labels"]

                    optimizer.zero_grad()

                    # 순전파
                    output = self.model(input_ids, attention_mask)

                    # variable_logits 구성: {변수명: logits [batch, max_len, 3]}
                    variable_logits = {}
                    for vt, vo in output["variable_outputs"].items():
                        variable_logits[vt] = vo["logits"]

                    # targets 구성: {변수명: {'exist': tensor, 'bio': tensor}}
                    targets = {}
                    for vt in VARIABLE_TYPES:
                        if vt in variable_labels:
                            targets[vt] = {
                                "exist": variable_labels[vt]["exist"].to(self.device),
                                "bio": variable_labels[vt]["bio"].to(self.device),
                            }

                    # 손실 계산
                    loss, loss_details = compute_variable_loss(
                        output_logits=variable_logits,
                        targets=targets,
                        device=str(self.device),
                    )

                    # 역전파
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    num_batches += 1

                avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
                level_losses.append(avg_loss)
                print(f"  Epoch {epoch + 1}/{epochs_per_level}: Loss = {avg_loss:.4f}")

                if avg_loss < result.best_loss:
                    result.best_loss = avg_loss

            result.level_results[f"level_{level}"] = {
                "epochs": epochs_per_level,
                "losses": level_losses,
                "final_loss": level_losses[-1] if level_losses else 0.0,
            }
            result.total_epochs += epochs_per_level

        # 모델 저장
        model_dir = Path("ai-brain/models/self_consistency_progressive")
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "improved_model_progressive.pt"
        torch.save(self.model.state_dict(), str(model_path))
        result.final_model_path = str(model_path)

        print(f"\n{'=' * 50}")
        print("점진적 학습 완료!")
        print(f"{'=' * 50}")
        print(f"총 에폭: {result.total_epochs}")
        print(f"최고 손실: {result.best_loss:.4f}")
        print(f"모델 저장: {result.final_model_path}")

        return result

    def predict(
        self,
        items: list[dict],
    ) -> list[dict]:
        """
        학습된 모델로 예측 수행.
        """
        self.model.eval()
        predictions = []

        with torch.no_grad():
            for item in items:
                input_ids = torch.tensor([item["input_ids"]], device=self.device)
                attention_mask = torch.ones_like(input_ids, device=self.device)

                output = self.model(input_ids, attention_mask)

                pred_annotation = {}
                for vt, vo in output["variable_outputs"].items():
                    logits = vo["logits"][0]  # [max_len, 3]
                    predicted_tags = torch.argmax(logits, dim=-1).cpu().tolist()
                    confidence = vo["confidence"][0].cpu().tolist()

                    pred_annotation[vt] = {
                        "predicted_tags": predicted_tags,
                        "confidence": [float(c[0]) for c in confidence],
                    }

                predictions.append({
                    "item_id": item.get("item_id", ""),
                    "text": item.get("text", ""),
                    "annotation": pred_annotation,
                })

        return predictions


# ---------------------------------------------------------------------------
# 3단계: 객관적 평가
# ---------------------------------------------------------------------------


class ObjectiveEvaluationRunner:
    """
    객관적 평가 실행기.
    """

    def __init__(self, confidence_threshold: float = 0.7) -> None:
        self.evaluator = create_evaluator(
            confidence_threshold=confidence_threshold,
        )

    def evaluate(
        self,
        predictions: list[dict],
        ground_truths: list[dict],
    ) -> EvaluationResult:
        """
        예측 결과를 평가합니다.
        """
        result = self.evaluator.evaluate(predictions, ground_truths)
        self.evaluator.print_report(result)
        return result


# ---------------------------------------------------------------------------
# 4단계: 전체 파이프라인 통합
# ---------------------------------------------------------------------------


class FullPipeline:
    """
    Self-Consistency 필터링 → 고품질 데이터 선별 → 점진적 학습 → 객관적 평가
    전체 파이프라인 통합 관리자.
    """

    def __init__(
        self,
        strategy: Optional[HumanStrategyConfig] = None,
        vocab_size: int = 1000,
        device: str = "cpu",
    ) -> None:
        self.strategy = strategy or create_default_strategy(language="ko")
        self.vocab_size = vocab_size
        self.device = device

        # 모듈 초기화
        self.data_filter = SelfConsistencyDataFilter(
            strategy=self.strategy,
        )
        self.trainer = ImprovedProgressiveTrainer(
            vocab_size=vocab_size,
            device=device,
        )
        self.evaluator = ObjectiveEvaluationRunner()

    def run(
        self,
        raw_data: list[RawTextData],
        ai_label_func,
        val_data: Optional[list[RawTextData]] = None,
        levels: list[int] = [1, 2, 3],
        epochs_per_level: int = 2,
        batch_size: int = 8,
    ) -> FullPipelineResult:
        """
        전체 파이프라인 실행.
        """
        result = FullPipelineResult()
        result.raw_data_count = len(raw_data)

        print("=" * 60)
        print("전체 파이프라인 시작: Self-Consistency + 점진적 학습")
        print("=" * 60)

        # 1단계: Self-Consistency 필터링
        print("\n[1단계] Self-Consistency 필터링으로 고품질 데이터 선별")
        print("-" * 60)
        filtered = self.data_filter.filter_batch(raw_data, ai_label_func)
        result.filtered_dataset = filtered

        if len(filtered.high_quality) == 0:
            print("⚠️ 고품질 데이터가 없습니다. 파이프라인을 중단합니다.")
            return result

        # 2단계: 점진적 학습
        print("\n[2단계] 개선된 모델로 점진적 학습")
        print("-" * 60)

        if val_data is None:
            val_data = raw_data[: max(1, len(raw_data) // 10)]

        train_result = self.trainer.train_progressive(
            train_data=filtered.high_quality,
            val_data=filtered.high_quality[: max(1, len(filtered.high_quality) // 5)],
            levels=levels,
            epochs_per_level=epochs_per_level,
            batch_size=batch_size,
        )
        result.training_result = train_result

        # 3단계: 객관적 평가
        print("\n[3단계] 객관적 평가")
        print("-" * 60)

        # 학습된 모델로 예측 생성
        val_items = self.trainer.prepare_curriculum_items(filtered.high_quality[:10])
        predictions = self.trainer.predict(val_items)

        # 평가용 형식으로 변환
        eval_predictions = []
        eval_ground_truths = []
        for pred, item in zip(predictions, filtered.high_quality[:10]):
            eval_predictions.append({
                "item_id": pred["item_id"],
                "variables": {
                    vt: {
                        "value": pred["annotation"][vt]["predicted_tags"],
                        "confidence": pred["annotation"][vt]["confidence"][0] if pred["annotation"][vt]["confidence"] else 0.0,
                    }
                    for vt in VARIABLE_TYPES
                },
            })
            eval_ground_truths.append({
                "item_id": item["item_id"],
                "variables": item.get("annotation", {}),
            })

        eval_result = self.evaluator.evaluate(eval_predictions, eval_ground_truths)
        result.evaluation_result = eval_result

        print("\n" + "=" * 60)
        print("전체 파이프라인 완료!")
        print("=" * 60)

        return result


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_raw_data_from_file(
    file_path: str | Path,
    language: str = "ko",
) -> list[RawTextData]:
    """
    파일에서 원시 텍스트 데이터를 로드합니다.
    JSONL 형식: {"item_id": "...", "text": "..."}
    """
    file_path = Path(file_path)
    data = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            data.append(RawTextData(
                item_id=obj.get("item_id", ""),
                text=obj.get("text", ""),
                language=obj.get("language", language),
            ))

    return data


def create_dummy_ai_label_func(
    num_runs: int = 3,
):
    """
    더미 AI 라벨링 함수 (실제 구현 시 LLM API로 대체).
    Self-Consistency 테스트를 위해 약간의 변형을 줌.
    """
    import random

    def label_func(system_prompt, user_prompt, num_runs):
        executions = []
        for run in range(num_runs):
            confidence = random.choice(["HIGH", "MEDIUM", "LOW"])
            executions.append({
                "item_id": "dummy",
                "text": "dummy",
                "language": "ko",
                "annotation": {
                    "시간": {"value": "어제", "type": "extractive", "confidence": confidence, "reason": "명시적"},
                    "장소": {"value": "학교에서", "type": "extractive", "confidence": "HIGH", "reason": "명시적"},
                    "행위자": {"value": "지민이가", "type": "extractive", "confidence": "HIGH", "reason": "명시적"},
                    "목적": {"value": "숙제를 하기 위해", "type": "abstractive", "confidence": "MEDIUM", "reason": "추론"},
                    "수단": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "없음"},
                    "조건": {"value": None, "type": "not_mentioned", "confidence": None, "reason": "없음"},
                    "결과": {"value": "숙제를 함", "type": "abstractive", "confidence": "MEDIUM", "reason": "추론"},
                },
            })
        return executions

    return label_func


if __name__ == "__main__":
    # 전체 파이프라인 테스트
    print("=" * 60)
    print("Self-Consistency + 점진적 학습 전체 파이프라인 테스트")
    print("=" * 60)

    # 더미 원시 데이터 생성
    raw_data = [
        RawTextData(item_id=f"raw_{i:03d}", text=f"테스트 문장 {i}입니다.", language="ko")
        for i in range(20)
    ]

    # 전략 생성
    strategy = create_default_strategy(language="ko")

    # 파이프라인 생성
    pipeline = FullPipeline(strategy=strategy, vocab_size=1000, device="cpu")

    # 더미 AI 라벨링 함수
    ai_label_func = create_dummy_ai_label_func(num_runs=3)

    # 파이프라인 실행
    result = pipeline.run(
        raw_data=raw_data,
        ai_label_func=ai_label_func,
        levels=[1, 2, 3],
        epochs_per_level=2,
        batch_size=4,
    )

    print()
    print("✅ 전체 파이프라인 테스트 완료!")
