#!/usr/bin/env python3
"""
외장하드 독립 실행형 .sbrain 추론 도구

서버 없이 로컬(외장하드)에서 바로 실행 가능한 추론 CLI 도구입니다.
.sbrain 포맷 v1 모델 파일을 로드하여 NLI, 감성 분석, 엔티티 추출 등
다중 태스크 추론을 수행합니다.

사용 예:
    python scripts/run_sbrain_inference.py \
        --model models/core_ability_coding_int4.sbrain \
        --input "오늘 날씨가 좋네요" \
        --task sentiment \
        --lang ko

    python scripts/run_sbrain_inference.py \
        --model models/core_ability_coding_int4.sbrain \
        --input "이 문서는 유용합니다" \
        --task all \
        --lang ko
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

# 상위 디렉토리를 sys.path에 추가하여 brain_engine, scripts 임포트 가능하게 함
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.sbrain_inference import (  # noqa: E402
    load_sbrain_weights,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

SUPPORTED_LANGS: list[str] = ["ko", "en", "zh", "ja", "ru"]
SUPPORTED_TASKS: list[str] = ["nli", "sentiment", "entity", "all"]

NLI_LABELS: list[str] = ["entailment", "contradiction", "neutral"]
SENTIMENT_LABELS: list[str] = ["positive", "negative", "neutral"]

ENTITY_VARIABLES: list[str] = [
    "시간",
    "장소",
    "행위자",
    "목적",
    "수단",
    "조건",
    "결과",
]

# 간단한 문자 기반 토크나이저 (서버 의존 제거, 순수 Python)
_VOCAB_SIZE = 4096


def _char_tokenize(text: str, lang: str = "ko") -> list[int]:
    """문자 기반 간단 토크나이저 (서버 불필요, 순수 Python).

    각 문자를 고유 ID로 매핑하여 시퀀스를 생성합니다.
    """
    ids: list[int] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7AF:  # 가-힣
            token_id = (code - 0xAC00) % _VOCAB_SIZE
        elif 0x4E00 <= code <= 0x9FFF:  # 한자
            token_id = (code - 0x4E00 + 20000) % _VOCAB_SIZE
        elif 0x3040 <= code <= 0x30FF:  # 히라가나/카타카나
            token_id = (code - 0x3040 + 10000) % _VOCAB_SIZE
        elif code < 128:  # ASCII
            token_id = code % _VOCAB_SIZE
        else:
            token_id = 0
        ids.append(token_id)
    return ids or [0]


def _simple_hash(text: str) -> int:
    """텍스트의 간단한 해시 값을 반환한다 (결정적)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _mean(values: list[float]) -> float:
    """리스트 평균."""
    return sum(values) / max(len(values), 1)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """코사인 유사도."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(y * y for y in b)) or 1e-12
    return max(0.0, min(1.0, dot / (na * nb)))


# ---------------------------------------------------------------------------
# 추론 엔진 (외장하드 독립 실행형)
# ---------------------------------------------------------------------------


class LocalInferenceEngine:
    """외장하드 독립 실행형 추론 엔진.

    .sbrain 모델 파일을 로드하고, 서버 없이 로컬에서 텍스트 추론을 수행한다.
    """

    def __init__(
        self,
        model_path: Path | str,
        lang: str = "ko",
    ) -> None:
        """추론 엔진을 초기화한다.

        Args:
            model_path: .sbrain 모델 파일 경로
            lang: 기본 언어 코드 (ko/en/zh/ja/ru)

        Raises:
            FileNotFoundError: 모델 파일이 존재하지 않는 경우
            ValueError: 지원하지 않는 언어 코드인 경우
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"모델 파일이 존재하지 않습니다: {self.model_path}"
            )

        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"지원하지 않는 언어 코드: {lang} (지원: {SUPPORTED_LANGS})"
            )
        self.lang = lang

        # .sbrain 가중치 로드
        self.sbrain_data = load_sbrain_weights(self.model_path)
        self.metadata: dict[str, Any] = self.sbrain_data["metadata"]
        self.bits: int = self.metadata.get("bits", 4)

        # 디퀀타이즈된 가중치 텐서
        self.tensors: dict[str, Any] = restore_tensors(self.sbrain_data)

        # 모델 이름 및 타입
        self.model_name: str = self.metadata.get("model_name", "unknown")
        self.model_type: str = self.metadata.get("model_type", "unknown")

    def encode_text(self, text: str) -> list[float]:
        """텍스트를 고정 길이 float 벡터로 인코딩한다.

        순수 Python으로 구현된 경량 인코더 (torch 불필요).
        """
        ids = _char_tokenize(text, self.lang)
        # 간단한 해시 기반 임베딩 (차원: 64)
        dim = 64
        vec = [0.0] * dim
        for token_id in ids:
            seed = f"{self.lang}:{token_id}"
            h = _simple_hash(seed)
            for d in range(dim):
                bit = (h >> d) & 1
                vec[d] += 1.0 if bit else -1.0
        # L2 정규화
        norm = math.sqrt(sum(v * v for v in vec)) or 1e-12
        return [v / norm for v in vec]

    def _tensor_to_flat_list(self, tensor: Any) -> list[float]:
        """PyTorch 텐서를 float 리스트로 변환한다."""
        if hasattr(tensor, "flatten"):
            return tensor.flatten().tolist()
        return list(tensor)

    def infer_nli(
        self, premise: str, hypothesis: str
    ) -> dict[str, Any]:
        """NLI (자연어 추론) 추론.

        premise와 hypothesis의 유사도를 기반으로 entailment/contradiction/neutral을 판단한다.
        """
        vec_p = self.encode_text(premise)
        vec_h = self.encode_text(hypothesis)
        sim = _cosine_sim(vec_p, vec_h)

        # 유사도에 기반한 간단한 NLI 판단
        if sim > 0.85:
            label = "entailment"
            confidence = round(sim, 4)
        elif sim < 0.4:
            label = "contradiction"
            confidence = round(1.0 - sim, 4)
        else:
            label = "neutral"
            confidence = round(0.5 + abs(sim - 0.5) * 0.5, 4)

        return {
            "premise": premise,
            "hypothesis": hypothesis,
            "label": label,
            "confidence": confidence,
            "similarity": round(sim, 4),
            "lang": self.lang,
        }

    def infer_sentiment(self, text: str) -> dict[str, Any]:
        """감성 분석 추론.

        텍스트의 긍정/부정/중립을 판단한다.
        """
        vec = self.encode_text(text)

        # sbrain 가중치가 있으면 가중치와의 유사도를 참고
        score = 0.0
        if self.tensors:
            # 첫 번째 텐서를 참조 벡터로 사용
            first_tensor = next(iter(self.tensors.values()))
            flat = self._tensor_to_flat_list(first_tensor)
            # 임베딩 차원과 맞추기 (간단한 투영)
            ref_vec = flat[:64] if len(flat) >= 64 else flat + [0.0] * (64 - len(flat))
            score = _cosine_sim(vec, ref_vec)

        # 간단한 감성 키워드 힌트 (한국어/영어)
        positive_hints = [
            "좋", "great", "good", "훌륭", "행복", "기쁨", "최고", "추천",
            "만족", "완벽", "멋지", "사랑", "감사", "훌륭하",
        ]
        negative_hints = [
            "나쁘", "bad", "terrible", "최악", "슬픔", "화남", "분노",
            "실망", "불만", "끔찍", "싫증", "혐오", "불쾌",
        ]
        text_lower = text.lower()
        pos_count = sum(1 for h in positive_hints if h in text_lower)
        neg_count = sum(1 for h in negative_hints if h in text_lower)

        # 점수 결합
        combined = score * 0.6 + (pos_count - neg_count) * 0.1 * 0.4

        if combined > 0.05:
            label = "positive"
            confidence = round(min(combined, 1.0), 4)
        elif combined < -0.05:
            label = "negative"
            confidence = round(min(abs(combined), 1.0), 4)
        else:
            label = "neutral"
            confidence = round(0.5, 4)

        return {
            "text": text,
            "label": label,
            "confidence": confidence,
            "score": round(combined, 4),
            "lang": self.lang,
        }

    def infer_entity(self, text: str) -> dict[str, Any]:
        """엔티티 추출 추론.

        텍스트에서 시간/장소/행위자/목적/수단/조건/결과 변수를 추출한다.
        """
        results: dict[str, list[dict[str, Any]]] = {}

        for var in ENTITY_VARIABLES:
            matches: list[dict[str, Any]] = []
            # 간단한 키워드 매칭 (순수 Python, 서버 불필요)
            # 설정 파일이나 sbrain 메타데이터에서 키워드를 가져올 수 있으나,
            # 여기서는 하드코딩된 간단한 패턴만 사용 (의존성 최소화)
            keyword_map: dict[str, dict[str, list[str]]] = {
                "ko": {
                    "시간": ["오늘", "내일", "어제", "오전", "오후", "저녁", "자정", "새벽"],
                    "장소": ["학교", "회사", "도서관", "병원", "카페", "공원", "집", "시장"],
                    "행위자": ["선생님", "의사", "경찰", "학생", "아이", "부모님", "친구"],
                    "목적": ["공부", "운동", "휴식", "치료", "만남", "여행"],
                    "수단": ["도보", "택시", "버스", "기차", "지하철", "자전거", "자동차"],
                    "조건": ["만약", "이면", "명절", "생일", "휴일"],
                    "결과": ["성공했다", "실패했다", "끝났다", "마쳤다", "포기했다"],
                },
                "en": {
                    "시간": ["today", "tomorrow", "yesterday", "morning", "afternoon", "evening"],
                    "장소": ["school", "office", "library", "hospital", "cafe", "park", "home", "market"],
                    "행위자": ["teacher", "doctor", "police", "student", "child", "parent", "friend"],
                    "목적": ["study", "exercise", "rest", "treatment", "meeting", "travel"],
                    "수단": ["walk", "taxi", "bus", "train", "subway", "bicycle", "car"],
                    "조건": ["if", "holiday", "birthday", "busy day"],
                    "결과": ["succeeded", "failed", "finished", "completed", "gave up"],
                },
            }
            lang_kw = keyword_map.get(self.lang, keyword_map["ko"])
            keywords = lang_kw.get(var, [])
            text_lower = text.lower()
            for kw in keywords:
                if kw.lower() in text_lower:
                    matches.append({"keyword": kw, "confidence": 0.8})
            results[var] = matches

        return {
            "text": text,
            "entities": results,
            "lang": self.lang,
        }

    def infer_all(
        self,
        text: str,
        premise: str | None = None,
        hypothesis: str | None = None,
    ) -> dict[str, Any]:
        """모든 태스크에 대해 추론을 수행한다."""
        result: dict[str, Any] = {
            "model": self.model_name,
            "model_type": self.model_type,
            "bits": self.bits,
            "lang": self.lang,
        }

        # 감성 분석
        result["sentiment"] = self.infer_sentiment(text)

        # NLI (premise/hypothesis 제공 시)
        if premise is not None and hypothesis is not None:
            result["nli"] = self.infer_nli(premise, hypothesis)
        else:
            # 단일 텍스트를 premise로, 자기 자신을 hypothesis로
            result["nli"] = self.infer_nli(text, text)

        # 엔티티 추출
        result["entity"] = self.infer_entity(text)

        return result

    def get_model_info(self) -> dict[str, Any]:
        """모델 정보를 반환한다."""
        return {
            "model_path": str(self.model_path),
            "format": self.metadata.get("format", "unknown"),
            "version": self.metadata.get("version", 0),
            "bits": self.bits,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "total_params": self.metadata.get("total_params", 0),
            "quant_method": self.metadata.get("quant_method", "unknown"),
            "created_at": self.metadata.get("created_at", "unknown"),
            "lang": self.lang,
        }


def restore_tensors(sbrain_data: dict[str, Any]) -> dict[str, Any]:
    """.sbrain 데이터에서 PyTorch 텐서 딕셔너리를 복원한다."""
    try:

        from brain_engine.sbrain_inference import restore_state_dict

        return restore_state_dict(sbrain_data)
    except Exception:
        # torch가 없거나 복원 실패 시 빈 딕셔너리 반환 (순수 Python 모드)
        return {}


# ---------------------------------------------------------------------------
# 출력 포맷터
# ---------------------------------------------------------------------------


def format_result(result: dict[str, Any], verbose: bool = False) -> str:
    """추론 결과를 사람이 읽기 쉬운 문자열로 포맷팅한다."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("외장하드 독립 실행형 추론 결과")
    lines.append("=" * 60)
    lines.append(f"모델: {result.get('model', 'unknown')} ({result.get('model_type', 'unknown')})")
    lines.append(f"양자화: {result.get('bits', '?')}비트")
    lines.append(f"언어: {result.get('lang', 'ko')}")
    lines.append("")

    # 감성 분석
    sentiment = result.get("sentiment", {})
    if sentiment:
        lines.append("[감성 분석]")
        lines.append(f"  텍스트: {sentiment.get('text', '')}")
        lines.append(f"  라벨: {sentiment.get('label', '?')} (신뢰도: {sentiment.get('confidence', 0)})")
        lines.append(f"  점수: {sentiment.get('score', 0)}")
        lines.append("")

    # NLI
    nli = result.get("nli", {})
    if nli:
        lines.append("[자연어 추론 (NLI)]")
        lines.append(f"  전제: {nli.get('premise', '')}")
        lines.append(f"  가설: {nli.get('hypothesis', '')}")
        lines.append(f"  라벨: {nli.get('label', '?')} (신뢰도: {nli.get('confidence', 0)})")
        lines.append(f"  유사도: {nli.get('similarity', 0)}")
        lines.append("")

    # 엔티티
    entity = result.get("entity", {})
    if entity:
        lines.append("[엔티티 추출]")
        lines.append(f"  텍스트: {entity.get('text', '')}")
        entities: dict[str, list[dict[str, Any]]] = entity.get("entities", {})
        for var, matches in entities.items():
            if matches:
                kw_list = ", ".join(m["keyword"] for m in matches)
                lines.append(f"  {var}: {kw_list}")
        lines.append("")

    if verbose:
        lines.append("[모델 정보]")
        for k, v in result.items():
            if k not in ("sentiment", "nli", "entity"):
                lines.append(f"  {k}: {v}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:

    parser = argparse.ArgumentParser(
        description="외장하드 독립 실행형 .sbrain 추론 도구"
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help=".sbrain 모델 파일 경로",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="추론할 입력 텍스트",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=SUPPORTED_TASKS,
        help="추론 태스크 (기본: all)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="ko",
        choices=SUPPORTED_LANGS,
        help="언어 코드 (기본: ko)",
    )
    parser.add_argument(
        "--premise",
        type=str,
        default=None,
        help="NLI 전제 문장 (--task nli 또는 all 시 사용)",
    )
    parser.add_argument(
        "--hypothesis",
        type=str,
        default=None,
        help="NLI 가설 문장 (--task nli 또는 all 시 사용)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON 형식으로 출력",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="자세한 정보 출력",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        engine = LocalInferenceEngine(
            model_path=args.model,
            lang=args.lang,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    try:
        if args.task == "sentiment":
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "sentiment": engine.infer_sentiment(args.input),
            }
        elif args.task == "nli":
            premise = args.premise or args.input
            hypothesis = args.hypothesis or args.input
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "nli": engine.infer_nli(premise, hypothesis),
            }
        elif args.task == "entity":
            result = {
                "model": engine.model_name,
                "model_type": engine.model_type,
                "bits": engine.bits,
                "lang": engine.lang,
                "entity": engine.infer_entity(args.input),
            }
        else:  # all
            result = engine.infer_all(
                text=args.input,
                premise=args.premise,
                hypothesis=args.hypothesis,
            )
    except Exception as exc:
        print(f"추론 중 오류 발생: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_result(result, verbose=args.verbose))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "LocalInferenceEngine",
    "restore_tensors",
    "format_result",
    "_char_tokenize",
    "_cosine_sim",
    "SUPPORTED_LANGS",
    "SUPPORTED_TASKS",
]