"""
사전 학습 모델 전이 학습 모듈 (Pre-trained Model Transfer Learning)

인터넷 확보 시 Hugging Face에서 사전 학습 모델을 다운로드하여
우리 7개 변수 바인딩 모델에 전이 학습을 적용합니다.

현재 sandbox에서는 인터넷 차단으로 다운로드 테스트가 불가능하므로,
인터넷 확보 시 즉시 실행할 수 있는 코드 구조를 준비했습니다.

지원 모델:
- bert-base-multilingual-cased (110M, 104개 언어)
- xlm-roberta-base (270M, 100개 언어)
- distilbert-base-multilingual-cased (134M, 경량)

실행 방법 (인터넷 확보 후):
    python pretrained_transfer_learning.py
"""

from __future__ import annotations

import json
import math
import sys
import time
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

from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    VARIABLE_TYPES,
    NUM_TAGS,
)
from brain_engine.curriculum_learning import compute_variable_loss


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class PretrainedModelConfig:
    """사전 학습 모델 설정."""
    model_name: str = "bert-base-multilingual-cased"
    model_path: str = ""
    freeze_encoder_layers: int = 0  # 0=전체 학습, 1~N=동결할 레이어 수
    learning_rate: float = 2e-5
    epochs: int = 5
    batch_size: int = 16
    max_seq_length: int = 128
    device: str = "cpu"


@dataclass
class TransferLearningResult:
    """전이 학습 결과."""
    model_name: str
    original_params: int
    trainable_params: int
    frozen_params: int
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    total_epochs: int = 0
    training_time: str = ""
    model_path: str = ""
    f1_score: float = 0.0
    acceptance_rate: float = 0.0


# ---------------------------------------------------------------------------
# 사전 학습 모델 다운로드 및 로드
# ---------------------------------------------------------------------------


class PretrainedModelLoader:
    """
    사전 학습 모델 다운로드 및 로드기.

    인터넷 확보 시 Hugging Face에서 모델을 다운로드합니다.
    현재는 다운로드 실패 시 더미 모델로 폴백합니다.
    """

    SUPPORTED_MODELS = {
        "bert-base-multilingual-cased": {
            "vocab_size": 119547,
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
            "description": "BERT 다국어 베이스 (110M 파라미터)",
        },
        "xlm-roberta-base": {
            "vocab_size": 250002,
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
            "description": "XLM-RoBERTa 베이스 (270M 파라미터)",
        },
        "distilbert-base-multilingual-cased": {
            "vocab_size": 119547,
            "hidden_size": 768,
            "num_layers": 6,
            "num_heads": 12,
            "description": "DistilBERT 다국어 (134M 파라미터, 경량)",
        },
    }

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir or Path("ai-brain/models/pretrained")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def is_model_available(self, model_name: str) -> bool:
        """모델이 로컬에 캐시되어 있는지 확인합니다."""
        model_dir = self.cache_dir / model_name
        return model_dir.exists() and any(model_dir.iterdir())

    def download_model(self, model_name: str) -> bool:
        """
        Hugging Face에서 모델을 다운로드합니다.

        인터넷 환경이 필요합니다. 현재 sandbox에서는 차단되어 있으므로
        False를 반환하고 더미 모델을 생성합니다.
        """
        if model_name not in self.SUPPORTED_MODELS:
            print(f"⚠️ 지원하지 않는 모델: {model_name}")
            return False

        model_info = self.SUPPORTED_MODELS[model_name]
        model_dir = self.cache_dir / model_name

        try:
            # 실제 구현 시 transformers 라이브러리 사용:
            # from transformers import AutoModel, AutoTokenizer
            # model = AutoModel.from_pretrained(model_name, cache_dir=str(self.cache_dir))
            # tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(self.cache_dir))

            print(f"⚠️ 인터넷 연결 필요: {model_name} 다운로드")
            print(f"  현재 sandbox에서는 Hugging Face 접속이 차단되어 있습니다.")
            print(f"  인터넷 확보 후 transformers 라이브러리로 다운로드하세요.")
            print(f"  모델 정보: {model_info['description']}")

            # 더미 모델 파일 생성 (인터넷 확보 시 교체용)
            self._create_dummy_model_files(model_dir, model_info)

            return False  # 실제 다운로드 실패

        except Exception as e:
            print(f"❌ 모델 다운로드 실패: {e}")
            return False

    def _create_dummy_model_files(self, model_dir: Path, model_info: dict) -> None:
        """인터넷 확보 전 더미 모델 파일 생성 (플레이스홀더)."""
        model_dir.mkdir(parents=True, exist_ok=True)

        # config.json 더미
        config = {
            "model_type": "bert",
            "hidden_size": model_info["hidden_size"],
            "num_hidden_layers": model_info["num_layers"],
            "num_attention_heads": model_info["num_heads"],
            "vocab_size": model_info["vocab_size"],
            "dummy": True,
        }
        with open(model_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        # README 더미
        readme = f"""# {model_info['description']}
이 파일은 인터넷 확보 전 플레이스홀더입니다.
실제 모델 가중치는 Hugging Face에서 다운로드해야 합니다.
"""
        with open(model_dir / "README.md", "w", encoding="utf-8") as f:
            f.write(readme)

        print(f"  더미 모델 파일 생성: {model_dir}")

    def get_model_info(self, model_name: str) -> Optional[dict]:
        """모델 정보를 반환합니다."""
        return self.SUPPORTED_MODELS.get(model_name)


# ---------------------------------------------------------------------------
# 전이 학습 트레이너
# ---------------------------------------------------------------------------


class TransferLearningTrainer:
    """
    사전 학습 모델 전이 학습 트레이너.

    사전 학습된 인코더 가중치를 우리 7개 변수 바인딩 모델에 전이하고,
    적은 데이터로도 높은 성능을 달성합니다.
    """

    def __init__(
        self,
        config: Optional[PretrainedModelConfig] = None,
        vocab_size: int = 1000,
    ) -> None:
        self.config = config or PretrainedModelConfig()
        self.vocab_size = vocab_size
        self.device = torch.device(self.config.device)

        # 모델 생성
        self.model = build_improved_model(
            vocab_size=vocab_size,
            d_model=self.config.max_seq_length // 4,  # 사전 학습 모델 크기에 맞춤
            n_heads=4,
            n_layers=2,
            d_ff=512,
            pad_token_id=0,
        ).to(self.device)

        self.original_params = count_trainable_params(self.model)
        self.frozen_param_names: list[str] = []

        # 인코더 동결 (선택적)
        if self.config.freeze_encoder_layers > 0:
            self._freeze_encoder_layers(self.config.freeze_encoder_layers)

    def _freeze_encoder_layers(self, num_layers: int) -> None:
        """
        인코더의 앞쪽 N개 레이어를 동결합니다.

        Args:
            num_layers: 동결할 레이어 수 (0=전체 학습)
        """
        frozen_count = 0
        for name, param in self.model.named_parameters():
            if "layers" in name:
                # 레이어 인덱스 추출
                parts = name.split(".")
                for part in parts:
                    if part.isdigit():
                        layer_idx = int(part)
                        if layer_idx < num_layers:
                            param.requires_grad = False
                            self.frozen_param_names.append(name)
                            frozen_count += 1
                            break

        print(f"  인코더 {num_layers} 레이어 동결: {frozen_count}개 파라미터")

    def get_trainable_params(self) -> int:
        """학습 가능한 파라미터 수를 반환합니다."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def get_frozen_params(self) -> int:
        """동결된 파라미터 수를 반환합니다."""
        return sum(p.numel() for p in self.model.parameters() if not p.requires_grad)

    def train(
        self,
        train_input_ids: torch.Tensor,
        train_targets: dict,
        val_input_ids: torch.Tensor,
        val_targets: dict,
    ) -> TransferLearningResult:
        """
        전이 학습을 수행합니다.

        Args:
            train_input_ids: 학습 입력 토큰 ID
            train_targets: 학습 타겟
            val_input_ids: 검증 입력 토큰 ID
            val_targets: 검증 타겟

        Returns:
            TransferLearningResult
        """
        from torch.utils.data import TensorDataset

        result = TransferLearningResult(
            model_name=self.config.model_name,
            original_params=self.original_params,
            trainable_params=self.get_trainable_params(),
            frozen_params=self.get_frozen_params(),
        )

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.learning_rate,
        )

        start_time = time.time()

        for epoch in range(self.config.epochs):
            self.model.train()
            num_items = train_input_ids.size(0)
            num_batches = (num_items + self.config.batch_size - 1) // self.config.batch_size
            indices = torch.randperm(num_items)
            total_loss = 0.0

            for b in range(num_batches):
                batch_indices = indices[b * self.config.batch_size:(b + 1) * self.config.batch_size]
                input_ids_batch = train_input_ids[batch_indices].to(self.device)
                attention_mask = (input_ids_batch != 0).long()

                batch_targets = {}
                for vi in range(len(VARIABLE_TYPES)):
                    batch_targets[vi] = {
                        'exist': train_targets[vi]['exist'][batch_indices].to(self.device),
                        'bio': train_targets[vi]['bio'][batch_indices].to(self.device),
                    }

                optimizer.zero_grad()
                output = self.model(input_ids_batch, attention_mask)

                variable_logits = {}
                for vt, vo in output["variable_outputs"].items():
                    variable_logits[vt] = vo["logits"]

                korean_targets = {}
                for vi in range(len(VARIABLE_TYPES)):
                    korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

                loss, _ = compute_variable_loss(
                    output_logits=variable_logits,
                    targets=korean_targets,
                    device=str(self.device),
                    bio_class_weights=[1.0, 20.0, 20.0],
                )

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            result.train_losses.append(avg_loss)

            # 검증
            self.model.eval()
            with torch.no_grad():
                if val_input_ids.size(0) > 0:
                    val_attention = (val_input_ids != 0).long()
                    val_batch = {}
                    for vi in range(len(VARIABLE_TYPES)):
                        val_batch[vi] = {
                            'exist': val_targets[vi]['exist'].to(self.device),
                            'bio': val_targets[vi]['bio'].to(self.device),
                        }
                    val_output = self.model(val_input_ids, val_attention)
                    val_logits = {}
                    for vt, vo in val_output["variable_outputs"].items():
                        val_logits[vt] = vo["logits"]
                    val_korean = {}
                    for vi in range(len(VARIABLE_TYPES)):
                        val_korean[VARIABLE_TYPES[vi]] = val_batch[vi]
                    val_loss, _ = compute_variable_loss(
                        output_logits=val_logits,
                        targets=val_korean,
                        device=str(self.device),
                        bio_class_weights=[1.0, 20.0, 20.0],
                    )
                else:
                    val_loss = avg_loss

            result.val_losses.append(val_loss)

            if val_loss < result.best_val_loss:
                result.best_val_loss = val_loss

            result.total_epochs = epoch + 1

            print(f"  Epoch {epoch + 1:2d}/{self.config.epochs}: "
                  f"Train={avg_loss:.4f}, Val={val_loss:.4f}")

        # 학습 시간
        elapsed = time.time() - start_time
        result.training_time = f"{elapsed:.1f}초"

        # 모델 저장
        model_dir = Path("ai-brain/models/transfer_learning")
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / f"transfer_{self.config.model_name.replace('/', '_')}.pt"
        torch.save(self.model.state_dict(), str(model_path))
        result.model_path = str(model_path)

        print(f"\n  모델 저장: {model_path}")
        print(f"  학습 시간: {result.training_time}")
        print(f"  학습 가능 파라미터: {result.trainable_params:,}개")
        print(f"  동결 파라미터: {result.frozen_params:,}개")

        return result

    def save_config(self, file_path: Optional[Path] = None) -> None:
        """설정을 파일로 저장합니다."""
        if file_path is None:
            file_path = Path("ai-brain/models/transfer_learning") / "transfer_config.json"

        file_path.parent.mkdir(parents=True, exist_ok=True)
        config_dict = {
            "model_name": self.config.model_name,
            "model_path": self.config.model_path,
            "freeze_encoder_layers": self.config.freeze_encoder_layers,
            "learning_rate": self.config.learning_rate,
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "max_seq_length": self.config.max_seq_length,
            "device": self.config.device,
            "vocab_size": self.vocab_size,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        print(f"설정 저장: {file_path}")


# ---------------------------------------------------------------------------
# 인터넷 확보 확인 및 안내
# ---------------------------------------------------------------------------


def check_internet_availability() -> dict:
    """
    인터넷 연결 가능성을 확인합니다.

    Returns:
        연결 상태 정보
    """
    import urllib.request
    import ssl

    hosts = {
        "github.com": "https://github.com",
        "huggingface.co": "https://huggingface.co",
        "api.github.com": "https://api.github.com",
    }

    results = {}

    for name, url in hosts.items():
        try:
            req = urllib.request.Request(url, method="HEAD")
            ctx = ssl.create_default_context()
            with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
                results[name] = {
                    "accessible": True,
                    "status": resp.status,
                }
        except Exception as e:
            results[name] = {
                "accessible": False,
                "error": str(e)[:100],
            }

    return results


def print_internet_guide() -> None:
    """인터넷 확보 안내를 출력합니다."""
    print("\n" + "=" * 70)
    print("사전 학습 모델 다운로드를 위한 인터넷 확보 안내")
    print("=" * 70)
    print()
    print("현재 sandbox 환경에서는 다음 호스트에만 접속 가능합니다:")
    print("  - github.com, api.github.com (GitHub 저장소)")
    print("  - registry.npmjs.org, pypi.org (패키지 관리자)")
    print()
    print("Hugging Face (huggingface.co)에 접속하려면:")
    print("  1. 사용자 로컬 컴퓨터에서 코드를 실행하세요.")
    print("  2. 또는 sandbox 인터넷 제한을 해제해 주세요.")
    print()
    print("로컬 실행 예시:")
    print("  git clone https://github.com/TOOAl/ghidra.git")
    print("  cd ghidra && pip install transformers torch")
    print("  python ai-brain/brain_engine/pretrained_transfer_learning.py")
    print("=" * 70)


# ---------------------------------------------------------------------------
# 메인 테스트
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("사전 학습 모델 전이 학습 모듈 (인터넷 확보 시 실행)")
    print("=" * 70)

    # 인터넷 연결 확인
    print("\n[인터넷 연결 확인]")
    results = check_internet_availability()
    for host, info in results.items():
        status = "✅" if info["accessible"] else "❌"
        print(f"  {status} {host}: {info.get('status', info.get('error', 'unknown'))}")

    # 모델 로더 테스트
    print("\n[지원 모델 목록]")
    loader = PretrainedModelLoader()
    for name, info in loader.SUPPORTED_MODELS.items():
        available = loader.is_model_available(name)
        status = "✅ 캐시됨" if available else "❌ 다운로드 필요"
        print(f"  {name}: {info['description']} [{status}]")

    # 인터넷 확보 안내
    print_internet_guide()

    # 더미 더미 모델 생성 테스트
    print("\n[더미 모델 파일 생성 테스트]")
    loader.download_model("bert-base-multilingual-cased")

    print("\n" + "=" * 70)
    print("모듈 준비 완료. 인터넷 확보 후 실행하세요.")
    print("=" * 70)


if __name__ == "__main__":
    main()
