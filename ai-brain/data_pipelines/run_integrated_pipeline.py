"""
통합 파이프라인 실행 스크립트 (Run Integrated Pipeline)

모든 주석 데이터 (기존 + 확장)를 로드하여 전체 파이프라인을 실행합니다.

흐름:
1. 모든 주석 데이터 로드 (annotated/ + expanded/)
2. LLM Teacher 자동 라벨링 (Self-Consistency 필터링)
3. 고품질 데이터 선별
4. 개선된 모델로 점진적 학습 (Adapter + Layer-wise LR + Multi-task Head)
5. 객관적 평가 (F1, Acceptance, ECE)

실행 방법:
    python run_integrated_pipeline.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch

# 기존 모듈 임포트
from data_pipelines.shared.human_strategy_config import create_default_strategy
from data_pipelines.hybrid_labeling_pipeline import LabelingTask
from data_pipelines.llm_teacher_labeling import LLMTeacherLabeler, LabelingConfig
from data_pipelines.self_consistency_progressive_training import (
    FullPipeline,
    RawTextData,
)
from brain_engine.objective_evaluation import create_evaluator


# ---------------------------------------------------------------------------
# 데이터 로더
# ---------------------------------------------------------------------------


def load_all_annotated_data(
    data_dirs: list[Path],
) -> list[RawTextData]:
    """
    모든 주석 데이터 디렉토리에서 데이터를 로드합니다.
    """
    all_data = []
    seen_texts = set()

    for data_dir in data_dirs:
        if not data_dir.exists():
            print(f"⚠️ 디렉토리 없음: {data_dir}")
            continue

        for file_path in sorted(data_dir.glob("*_annotated.jsonl")) + sorted(
            data_dir.glob("*_expanded.jsonl")
        ):
            print(f"  로드: {file_path.name}")
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    if text in seen_texts:
                        continue
                    seen_texts.add(text)
                    all_data.append(
                        RawTextData(
                            item_id=obj.get("item_id", ""),
                            text=text,
                            language=obj.get("language", "ko"),
                        )
                    )

    print(f"\n총 로드 데이터: {len(all_data)}개 (중복 제거 후)")
    return all_data


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("통합 파이프라인 실행: Self-Consistency + 점진적 학습 + 객관적 평가")
    print("=" * 70)

    # 데이터 디렉토리
    data_dirs = [
        Path("ai-brain/data/annotated"),
        Path("ai-brain/data/expanded"),
    ]

    # 1단계: 모든 데이터 로드
    print("\n[1단계] 모든 주석 데이터 로드")
    print("-" * 70)
    raw_data = load_all_annotated_data(data_dirs)

    if len(raw_data) == 0:
        print("⚠️ 로드된 데이터가 없습니다. 파이프라인을 중단합니다.")
        return

    # 언어별 분포 출력
    lang_counts = {}
    for item in raw_data:
        lang_counts[item.language] = lang_counts.get(item.language, 0) + 1
    for lang, count in sorted(lang_counts.items()):
        print(f"  {lang.upper()}: {count}개")

    # 2단계: 전략 생성
    print("\n[2단계] 인간 전략 생성")
    print("-" * 70)
    strategy = create_default_strategy(language="ko")

    # 3단계: LLM Teacher 라벨러 생성
    print("\n[3단계] LLM Teacher 라벨러 생성")
    print("-" * 70)
    labeling_config = LabelingConfig(
        language="ko",
        num_consistency_runs=3,
        consistency_threshold=0.67,
        mode="local_simulation",
    )
    labeler = LLMTeacherLabeler(config=labeling_config)

    # AI 라벨링 함수
    def ai_label_func(system_prompt, user_prompt, num_runs):
        return labeler._local_simulation_label(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_runs=num_runs,
        )

    # 4단계: 전체 파이프라인 실행
    print("\n[4단계] 전체 파이프라인 실행")
    print("-" * 70)

    pipeline = FullPipeline(
        strategy=strategy,
        vocab_size=1000,
        device="cpu",
    )

    result = pipeline.run(
        raw_data=raw_data[:200],  # 처음 200개만 사용 (CPU 환경 고려)
        ai_label_func=ai_label_func,
        levels=[1, 2, 3],
        epochs_per_level=2,
        batch_size=8,
    )

    # 5단계: 결과 요약
    print("\n" + "=" * 70)
    print("통합 파이프라인 최종 결과")
    print("=" * 70)

    if result.filtered_dataset:
        print(f"원시 데이터: {result.raw_data_count}개")
        print(f"고품질 데이터: {result.filtered_dataset.filtered_count}개")
        print(f"통과율: {result.filtered_dataset.pass_rate:.2%}")
        print(f"인간 검토 큐: {len(result.filtered_dataset.human_review_queue)}개")

    if result.training_result:
        print(f"\n점진적 학습:")
        print(f"  총 에폭: {result.training_result.total_epochs}")
        print(f"  최고 손실: {result.training_result.best_loss:.4f}")
        print(f"  모델 저장: {result.training_result.final_model_path}")
        for level, info in result.training_result.level_results.items():
            print(f"  {level}: 최종 손실 {info['final_loss']:.4f}")

    if result.evaluation_result:
        print(f"\n객관적 평가:")
        print(f"  Macro F1: {result.evaluation_result.macro_f1:.4f}")
        print(f"  Acceptance Rate: {result.evaluation_result.acceptance_rate:.4f}")
        print(f"  ECE: {result.evaluation_result.expected_calibration_error:.4f}")
        print(f"  목표 F1 >= 0.75: {'✅' if result.evaluation_result.macro_f1 >= 0.75 else '❌'}")
        print(f"  목표 Acceptance >= 0.80: {'✅' if result.evaluation_result.acceptance_rate >= 0.80 else '❌'}")

    print("\n" + "=" * 70)
    print("통합 파이프라인 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
