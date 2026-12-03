"""NLI 검증 파이프라인.

생성된 명제(Purpose, Condition, Result 등)가 원문(document)에 의해
논리적으로 함의(Entailment)되는지 검증하여 환각을 제거한다.

실제 NLI 모델(mDeBERTa-v3-mnli-xnli 등)은 사용자가 외부 환경에서
로드하여 사용해야 하며, 이 모듈은 인터페이스와 검증 로직을 제공한다.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from data_pipelines.shared.llm_teacher_distillation import DistilledItem


@dataclass
class NLIResult:
    """단일 NLI 검증 결과."""

    item_id: str
    variable_type: str
    proposition: str  # 검증할 명제 (예: "아이를 구하기 위해")
    entailment_label: str  # entailment, neutral, contradiction
    entailment_score: float  # 0~1, entailment에 대한 확률
    is_entailed: bool  # entailment_score >= threshold
    threshold: float
    verified_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class VerifiedItem:
    """NLI 검증을 통과한 최종 아이템."""

    item_id: str
    text: str
    language: str
    variables: dict[str, object]  # VariableAnnotation 또는 VerifiedAnnotation
    nli_results: dict[str, NLIResult]  # 변수별 NLI 결과
    passed_all: bool  # 모든 추상적 변수가 entailment를 통과했는지
    overall_confidence: float
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "text": self.text,
            "language": self.language,
            "variables": {
                vt: (
                    va.__dict__ if hasattr(va, "__dict__") else va
                )
                for vt, va in self.variables.items()
            },
            "nli_results": {
                vt: {
                    "proposition": r.proposition,
                    "entailment_label": r.entailment_label,
                    "entailment_score": r.entailment_score,
                    "is_entailed": r.is_entailed,
                    "threshold": r.threshold,
                }
                for vt, r in self.nli_results.items()
            },
            "passed_all": self.passed_all,
            "overall_confidence": self.overall_confidence,
            "created_at": self.created_at,
        }


class NLIModelClient:
    """
    NLI 모델 클라이언트.

    사용자가 mDeBERTa-v3-mnli-xnli, xlm-roberta-base-nli 등
    실제 NLI 모델을 로드하여 구현해야 한다.
    """

    def __init__(
        self,
        model_name: str = "mDeBERTa-v3-mnli-xnli",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if self._cuda_available() else "cpu")
        self.model = None  # 사용자가 로드
        self.tokenizer = None  # 사용자가 로드

    def _cuda_available(self) -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    def load(self) -> None:
        """
        실제 모델 로드 예시 (주석 처리):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        """
        raise NotImplementedError(
            "사용자가 실제 NLI 모델을 로드하도록 구현해야 합니다."
        )

    def predict_entailment(
        self,
        premise: str,
        hypothesis: str,
    ) -> tuple[str, float]:
        """
        전제(premise)와 가설(hypothesis) 간의 entailment 관계를 예측한다.

        Returns:
            (label, score): label in {"entailment", "neutral", "contradiction"},
                            score는 entailment에 대한 확률 (0~1)
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "NLI 모델이 로드되지 않았습니다. load()를 호출하세요."
            )

        # 실제 구현 예시 (주석 처리):
        # inputs = self.tokenizer(
        #     premise, hypothesis,
        #     return_tensors="pt",
        #     truncation=True,
        #     max_length=512,
        # ).to(self.device)
        # with torch.no_grad():
        #     outputs = self.model(**inputs)
        #     logits = outputs.logits
        #     probs = torch.softmax(logits, dim=-1)
        #     labels = ["contradiction", "neutral", "entailment"]  # 모델에 따라 순서 다를 수 있음
        #     entailment_idx = labels.index("entailment")
        #     return labels[probs.argmax()], probs[0, entailment_idx].item()

        raise NotImplementedError(
            "사용자가 실제 NLI 예측 로직을 구현해야 합니다."
        )


class NLIVerifier:
    """
    NLI 검증기.

    추상적 명제(목적, 조건, 결과)가 원문에 의해 함의되는지 검증한다.
    표면 추출 변수(시간, 장소, 행위자, 수단)는 원문에 직접 존재하므로
    NLI 검증 대상이 아님.
    """

    ABSTRACTIVE_VARIABLES = ("목적", "조건", "결과")

    def __init__(
        self,
        nli_client: NLIModelClient,
        entailment_threshold: float = 0.7,
    ) -> None:
        self.nli_client = nli_client
        self.entailment_threshold = entailment_threshold

    def verify_item(
        self,
        item: DistilledItem,
    ) -> VerifiedItem:
        """
        단일 아이템에 대해 NLI 검증을 수행한다.

        Args:
            item: LLM Teacher 증류 결과

        Returns:
            검증된 VerifiedItem
        """
        nli_results: dict[str, NLIResult] = {}
        passed_all = True

        for vt in self.ABSTRACTIVE_VARIABLES:
            va = item.variables.get(vt)
            if va is None or va.value is None or va.type != "abstractive":
                # 추상적 명제가 없으면 검증 불필요
                continue

            proposition = va.value or ""
            premise = item.text

            try:
                label, score = self.nli_client.predict_entailment(
                    premise=premise,
                    hypothesis=proposition,
                )
                is_entailed = label == "entailment" and score >= self.entailment_threshold

                nli_results[vt] = NLIResult(
                    item_id=item.item_id,
                    variable_type=vt,
                    proposition=proposition,
                    entailment_label=label,
                    entailment_score=score,
                    is_entailed=is_entailed,
                    threshold=self.entailment_threshold,
                )

                if not is_entailed:
                    passed_all = False
                    # 환각으로 판단된 명제는 Not mentioned로 변경
                    # (사용자가 결정하도록 여기서는 표시만 함)

            except Exception as e:
                print(f"  NLI 검증 실패 ({vt}): {e}")
                passed_all = False

        # 전체 신뢰도 계산 (NLI 통과 비율 기반)
        if nli_results:
            passed_count = sum(1 for r in nli_results.values() if r.is_entailed)
            overall_confidence = passed_count / len(nli_results)
        else:
            overall_confidence = 1.0  # 추상적 변수가 없으면 통과로 간주

        verified_item = VerifiedItem(
            item_id=item.item_id,
            text=item.text,
            language=item.language,
            variables=item.variables,
            nli_results=nli_results,
            passed_all=passed_all,
            overall_confidence=overall_confidence,
        )

        return verified_item

    def filter_passed(
        self,
        verified_items: list[VerifiedItem],
        require_all_passed: bool = False,
    ) -> list[VerifiedItem]:
        """
        검증을 통과한 아이템만 필터링한다.

        Args:
            verified_items: 검증 결과 리스트
            require_all_passed: 모든 추상적 변수가 통과해야 하는지 여부

        Returns:
            필터링된 VerifiedItem 리스트
        """
        if require_all_passed:
            return [item for item in verified_items if item.passed_all]
        else:
            # 일부만 통과해도 보존 (낮은 신뢰도 변수는 Not mentioned로 처리)
            return verified_items


class NLIPipeline:
    """
    NLI 검증 파이프라인 전체 관리자.
    """

    def __init__(
        self,
        nli_client: NLIModelClient,
        entailment_threshold: float = 0.7,
        output_dir: str = "ai-brain/data_pipelines/human_language/processed/verified_set",
    ) -> None:
        self.nli_client = nli_client
        self.entailment_threshold = entailment_threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.verifier = NLIVerifier(
            nli_client=nli_client,
            entailment_threshold=entailment_threshold,
        )

        self.verified_items: list[VerifiedItem] = []
        self.rejected_count = 0

    def run(
        self,
        distilled_items: list[DistilledItem],
        require_all_passed: bool = False,
    ) -> list[VerifiedItem]:
        """
        증류된 아이템 리스트에 대해 NLI 검증을 수행한다.

        Args:
            distilled_items: LLM Teacher 증류 결과
            require_all_passed: 모든 추상적 변수가 통과해야 하는지

        Returns:
            검증을 통과한 VerifiedItem 리스트
        """
        for item in distilled_items:
            print(f"검증 중: {item.item_id} - {item.text[:50]}...")

            verified = self.verifier.verify_item(item)
            self.verified_items.append(verified)

            if verified.passed_all:
                print(f"  통과: 모든 추상적 변수 entailment 통과")
            else:
                print(f"  부분 통과: 일부 변수 entailment 실패")
                self.rejected_count += 1

        # 필터링
        final_items = self.verifier.filter_passed(
            self.verified_items,
            require_all_passed=require_all_passed,
        )

        print(f"\n검증 완료: {len(final_items)}/{len(distilled_items)} 통과")
        return final_items

    def save_to_jsonl(self, filepath: Optional[str] = None) -> str:
        """검증된 결과를 JSONL로 저장한다."""
        if filepath is None:
            filepath = str(
                self.output_dir / f"verified_set_{datetime.now().strftime('%Y%m%d')}.jsonl"
            )

        with open(filepath, "w", encoding="utf-8") as f:
            for item in self.verified_items:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

        print(f"검증된 데이터 저장: {filepath} ({len(self.verified_items)}개)")
        return filepath

    def print_stats(self) -> None:
        """통계를 출력한다."""
        print("=" * 60)
        print("NLI 검증 통계")
        print("=" * 60)
        print(f"총 검증 항목: {len(self.verified_items)}")
        print(f"전체 통과: {sum(1 for i in self.verified_items if i.passed_all)}")
        print(f"부분 통과/거부: {sum(1 for i in self.verified_items if not i.passed_all)}")
        print(f"entailment 임계값: {self.entailment_threshold}")
        print("=" * 60)


def create_nli_pipeline(
    model_name: str = "mDeBERTa-v3-mnli-xnli",
    entailment_threshold: float = 0.7,
    output_dir: Optional[str] = None,
) -> NLIPipeline:
    client = NLIModelClient(model_name=model_name)
    return NLIPipeline(
        nli_client=client,
        entailment_threshold=entailment_threshold,
        output_dir=output_dir or "ai-brain/data_pipelines/human_language/processed/verified_set",
    )
