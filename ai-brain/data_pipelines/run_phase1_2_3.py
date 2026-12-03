"""Phase 1~3 통합 실행 스크립트.

사용자 제안 순서:
1. LLM Teacher 증류 (50,000문장 자동 라벨링 + Self-Consistency 필터링)
2. NLI 검증 (원문 함의 검증으로 환각 제거)
3. Phase 2: Core Brain v1 프로토타입 학습 (mmBERT + GLiNER2 + 명제 디코더)

이후: 국가 공인 시험/교과서로 검증 및 보완.

실제 LLM API 호출과 GPU 학습은 사용자 환경에서 수행해야 하며,
이 스크립트는 인프라와 인터페이스를 제공한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipelines.shared.llm_teacher_distillation import (
    DistillationConfig,
    create_distillation_pipeline,
)
from data_pipelines.shared.nli_verification import (
    create_nli_pipeline,
)
from brain_engine.phase2_core_brain_training import (
    Phase2Config,
    create_model_from_config,
)


def cmd_step1_distill(args: argparse.Namespace) -> None:
    """1단계: LLM Teacher 증류."""
    print("=" * 60)
    print("1단계: LLM Teacher 증류")
    print("=" * 60)

    config = DistillationConfig(
        teacher_model=args.teacher_model,
        api_endpoint=args.api_endpoint,
        api_key_env=args.api_key_env,
        num_samples_per_sentence=args.num_samples,
        consistency_threshold=args.consistency_threshold,
        max_sentences=args.max_sentences,
    )

    pipeline = create_distillation_pipeline(config)

    # 입력 문장 로드
    if not args.input_file or not Path(args.input_file).exists():
        print(f"오류: 입력 파일이 없습니다: {args.input_file}")
        print("먼저 국가 공인 시험/교과서 문장을 JSONL로 준비하세요.")
        print('형식: {"sentence_id": "id1", "text": "문장", "language": "ko"}')
        return

    sentences = []
    with open(args.input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sentences.append(json.loads(line))

    print(f"입력 문장 수: {len(sentences)}")
    print(f"Teacher 모델: {config.teacher_model}")
    print(f"Self-Consistency 반복: {config.num_samples_per_sentence}회")
    print(f"합의 임계값: {config.consistency_threshold}")
    print()

    # 실제 Teacher 호출은 사용자 환경에서 수행 필요
    # 여기서는 인터페이스만 시연
    print("[주의] 실제 LLM API 호출은 사용자 환경에서 수행해야 합니다.")
    print("       아래는 코드 구조 시연용 더미 실행입니다.")
    print()

    distilled = pipeline.run(sentences)
    pipeline.save_to_jsonl(args.output_file)
    pipeline.print_stats()


def cmd_step2_nli(args: argparse.Namespace) -> None:
    """2단계: NLI 검증."""
    print("=" * 60)
    print("2단계: NLI 검증 (환각 제거)")
    print("=" * 60)

    if not args.input_file or not Path(args.input_file).exists():
        print(f"오류: 입력 파일이 없습니다: {args.input_file}")
        return

    pipeline = create_nli_pipeline(
        model_name=args.nli_model,
        entailment_threshold=args.threshold,
        output_dir=args.output_dir,
    )

    # 증류된 데이터 로드
    from data_pipelines.shared.llm_teacher_distillation import DistilledItem

    distilled_items = []
    with open(args.input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                # DistilledItem으로 변환 (간단히)
                distilled_items.append(data)

    print(f"입력 항목 수: {len(distilled_items)}")
    print(f"NLI 모델: {args.nli_model}")
    print(f"Entailment 임계값: {args.threshold}")
    print()

    print("[주의] 실제 NLI 모델 로드 및 추론은 사용자 환경에서 수행해야 합니다.")
    print("       mDeBERTa-v3-mnli-xnli 또는 xlm-roberta-base-nli 등을 사용하세요.")
    print()

    # 실제 검증은 사용자 환경에서 수행
    pipeline.print_stats()


def cmd_step3_train(args: argparse.Namespace) -> None:
    """3단계: Phase 2 Core Brain v1 학습."""
    print("=" * 60)
    print("3단계: Core Brain v1 프로토타입 학습")
    print("=" * 60)

    config = Phase2Config(
        model_name=args.model_name,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        max_len=args.max_len,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
    )

    model = create_model_from_config(config)
    print(f"모델 생성: {sum(p.numel() for p in model.parameters()):,} 파라미터")
    print(f"훈련 데이터: {args.train_file}")
    print(f"검증 데이터: {args.val_file or '(없음)'}")
    print(f"출력 디렉토리: {args.output_dir}")
    print()

    print("[주의] 실제 GPU 학습은 사용자 환경에서 수행해야 합니다.")
    print("       trainer = Phase2Trainer(model, config)")
    print("       trainer.train(train_loader, val_loader)")
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1~3: 핵심 두뇌 모델 학습 파이프라인"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1단계: 증류
    step1 = subparsers.add_parser("step1-distill", help="LLM Teacher 증류")
    step1.add_argument("--input-file", required=True, help="입력 문장 JSONL")
    step1.add_argument("--output-file", required=True, help="증류 결과 JSONL")
    step1.add_argument("--teacher-model", required=True, help="Teacher 모델명 (예: gpt-4o, amazon-ergo)")
    step1.add_argument("--api-endpoint", help="API 엔드포인트")
    step1.add_argument("--api-key-env", help="API 키 환경 변수명")
    step1.add_argument("--num-samples", type=int, default=3, help="Self-Consistency 반복 횟수")
    step1.add_argument("--consistency-threshold", type=float, default=0.67, help="합의 임계값")
    step1.add_argument("--max-sentences", type=int, default=50000, help="최대 문장 수")
    step1.set_defaults(func=cmd_step1_distill)

    # 2단계: NLI 검증
    step2 = subparsers.add_parser("step2-nli", help="NLI 검증")
    step2.add_argument("--input-file", required=True, help="증류된 데이터 JSONL")
    step2.add_argument("--output-dir", default="ai-brain/data_pipelines/human_language/processed/verified_set")
    step2.add_argument("--nli-model", default="mDeBERTa-v3-mnli-xnli", help="NLI 모델명")
    step2.add_argument("--threshold", type=float, default=0.7, help="Entailment 임계값")
    step2.set_defaults(func=cmd_step2_nli)

    # 3단계: 학습
    step3 = subparsers.add_parser("step3-train", help="Core Brain v1 학습")
    step3.add_argument("--train-file", required=True, help="훈련 데이터 JSONL")
    step3.add_argument("--val-file", help="검증 데이터 JSONL")
    step3.add_argument("--output-dir", default="ai-brain/models/phase2_core_brain_v1")
    step3.add_argument("--model-name", default="mmBERT-base")
    step3.add_argument("--vocab-size", type=int, default=30522)
    step3.add_argument("--d-model", type=int, default=768)
    step3.add_argument("--n-heads", type=int, default=12)
    step3.add_argument("--n-layers", type=int, default=12)
    step3.add_argument("--d-ff", type=int, default=3072)
    step3.add_argument("--max-len", type=int, default=512)
    step3.add_argument("--batch-size", type=int, default=16)
    step3.add_argument("--lr", type=float, default=2e-5)
    step3.add_argument("--epochs", type=int, default=5)
    step3.set_defaults(func=cmd_step3_train)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
