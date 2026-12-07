#!/usr/bin/env python3
"""
다언어(ko/en/zh/ja/ru) × 다중 태스크(sentiment/nli/entity/all) 검증 스크립트

외장하드 독립 실행형 .sbrain 모델이 5개 언어로 4개 태스크를
오류 없이 수행하는지 검증한다.

각 언어-태스크 조합에 대해:
  1. 추론 실행 (예외 없음)
  2. 결과 구조 검증 (필수 키 존재)
  3. 언어 코드 일치 확인
  4. 신뢰도 범위 검증 (0.0 ~ 1.0)

서버 불필요, 외부 API 호출 없음, 순수 Python + CPU-only.

사용 예:
    python scripts/validate_multilingual.py
    python scripts/validate_multilingual.py --model models/core_ability_coding_int4.sbrain --json
    python scripts/validate_multilingual.py --lang ko --task sentiment --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from scripts.run_sbrain_inference import (  # noqa: E402
    SUPPORTED_LANGS,
    LocalInferenceEngine,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

TASKS: list[str] = ["sentiment", "nli", "entity", "all"]

# 테스트용 다언어 샘플 텍스트
SAMPLE_TEXTS: dict[str, dict[str, str]] = {
    "ko": {
        "sentiment": "오늘 날씨가 정말 좋네요",
        "nli_premise": "날씨가 맑습니다",
        "nli_hypothesis": "외출하기 좋은 날입니다",
        "entity": "오늘 도서관에서 공부합니다",
        "all": "오늘 날씨가 좋네요",
    },
    "en": {
        "sentiment": "I am very happy today",
        "nli_premise": "The weather is clear",
        "nli_hypothesis": "It is a good day to go out",
        "entity": "I study at the library today",
        "all": "The weather is nice today",
    },
    "zh": {
        "sentiment": "今天天气真好",
        "nli_premise": "天气很晴朗",
        "nli_hypothesis": "适合外出",
        "entity": "今天我在图书馆学习",
        "all": "今天天气真好",
    },
    "ja": {
        "sentiment": "今日は天気がとても良いです",
        "nli_premise": "天気が晴れです",
        "nli_hypothesis": "出かけるのに良い日です",
        "entity": "今日は図書館で勉強します",
        "all": "今日は天気が良いです",
    },
    "ru": {
        "sentiment": "Сегодня очень хорошая погода",
        "nli_premise": "Погода ясная",
        "nli_hypothesis": "Сегодня хороший день для прогулки",
        "entity": "Сегодня я учусь в библиотеке",
        "all": "Сегодня хорошая погода",
    },
}

# 태스크별 필수 결과 키
TASK_RESULT_KEYS: dict[str, list[str]] = {
    "sentiment": ["label", "confidence"],
    "nli": ["label", "confidence"],
    "entity": ["entities"],
    "all": ["sentiment", "nli", "entity"],
}

# NLI 유효 라벨
NLI_LABELS: set[str] = {"entailment", "contradiction", "neutral"}

# 감성 분석 유효 라벨
SENTIMENT_LABELS: set[str] = {"positive", "negative", "neutral"}


# ---------------------------------------------------------------------------
# 검증 함수
# ---------------------------------------------------------------------------


def _validate_sentiment_result(
    result: dict[str, Any], lang: str
) -> list[str]:
    """감성 분석 결과를 검증한다.

    Returns:
        list[str]: 검증 오류 메시지 목록 (빈 리스트면 통과)
    """
    errors: list[str] = []
    for key in TASK_RESULT_KEYS["sentiment"]:
        if key not in result:
            errors.append(f"sentiment: 누락된 키 '{key}'")
            continue
    if "label" in result and result["label"] not in SENTIMENT_LABELS:
        errors.append(
            f"sentiment: 유효하지 않은 라벨 '{result['label']}' "
            f"(예상: {SENTIMENT_LABELS})"
        )
    if "confidence" in result:
        conf = result["confidence"]
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            errors.append(f"sentiment: 유효하지 않은 신뢰도 '{conf}'")
    if result.get("lang") != lang:
        errors.append(f"sentiment: 언어 코드 불일치 (예상: {lang}, 실제: {result.get('lang')})")
    return errors


def _validate_nli_result(result: dict[str, Any], lang: str) -> list[str]:
    """NLI 결과를 검증한다."""
    errors: list[str] = []
    for key in TASK_RESULT_KEYS["nli"]:
        if key not in result:
            errors.append(f"nli: 누락된 키 '{key}'")
    if "label" in result and result["label"] not in NLI_LABELS:
        errors.append(
            f"nli: 유효하지 않은 라벨 '{result['label']}' "
            f"(예상: {NLI_LABELS})"
        )
    if "confidence" in result:
        conf = result["confidence"]
        if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
            errors.append(f"nli: 유효하지 않은 신뢰도 '{conf}'")
    if "similarity" in result:
        sim = result["similarity"]
        if not isinstance(sim, (int, float)) or not (0.0 <= sim <= 1.0):
            errors.append(f"nli: 유효하지 않은 유사도 '{sim}'")
    if result.get("lang") != lang:
        errors.append(f"nli: 언어 코드 불일치 (예상: {lang}, 실제: {result.get('lang')})")
    return errors


def _validate_entity_result(result: dict[str, Any], lang: str) -> list[str]:
    """엔티티 추출 결과를 검증한다."""
    errors: list[str] = []
    if "entities" not in result:
        errors.append("entity: 누락된 키 'entities'")
    elif not isinstance(result["entities"], dict):
        errors.append("entity: 'entities'가 dict가 아님")
    if result.get("lang") != lang:
        errors.append(f"entity: 언어 코드 불일치 (예상: {lang}, 실제: {result.get('lang')})")
    return errors


def _validate_all_result(result: dict[str, Any], lang: str) -> list[str]:
    """전체 태스크 결과를 검증한다."""
    errors: list[str] = []
    for key in TASK_RESULT_KEYS["all"]:
        if key not in result:
            errors.append(f"all: 누락된 키 '{key}'")
    if "model" not in result:
        errors.append("all: 누락된 키 'model'")
    if "bits" not in result:
        errors.append("all: 누락된 키 'bits'")
    if result.get("lang") != lang:
        errors.append(f"all: 언어 코드 불일치 (예상: {lang}, 실제: {result.get('lang')})")
    return errors


# ---------------------------------------------------------------------------
# 검증 실행
# ---------------------------------------------------------------------------


def validate_language_task(
    engine: LocalInferenceEngine,
    lang: str,
    task: str,
) -> dict[str, Any]:
    """단일 언어-태스크 조합을 검증한다.

    Args:
        engine: 추론 엔진 인스턴스
        lang: 언어 코드
        task: 태스크 (sentiment/nli/entity/all)

    Returns:
        dict: 검증 결과 (passed, errors, latency_ms, result)
    """
    sample = SAMPLE_TEXTS.get(lang, SAMPLE_TEXTS["ko"])
    errors: list[str] = []
    result: dict[str, Any] = {}
    start = time.perf_counter()

    try:
        if task == "sentiment":
            result = engine.infer_sentiment(sample["sentiment"])
            errors = _validate_sentiment_result(result, lang)
        elif task == "nli":
            result = engine.infer_nli(sample["nli_premise"], sample["nli_hypothesis"])
            errors = _validate_nli_result(result, lang)
        elif task == "entity":
            result = engine.infer_entity(sample["entity"])
            errors = _validate_entity_result(result, lang)
        elif task == "all":
            result = engine.infer_all(
                text=sample["all"],
                premise=sample["nli_premise"],
                hypothesis=sample["nli_hypothesis"],
            )
            errors = _validate_all_result(result, lang)
            # 중첩 결과도 검증
            if "sentiment" in result and isinstance(result["sentiment"], dict):
                errors.extend(_validate_sentiment_result(result["sentiment"], lang))
            if "nli" in result and isinstance(result["nli"], dict):
                errors.extend(_validate_nli_result(result["nli"], lang))
            if "entity" in result and isinstance(result["entity"], dict):
                errors.extend(_validate_entity_result(result["entity"], lang))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{task}: 예외 발생 - {exc}")
        result = {}

    latency_ms = round((time.perf_counter() - start) * 1000.0, 4)

    return {
        "lang": lang,
        "task": task,
        "passed": len(errors) == 0,
        "errors": errors,
        "latency_ms": latency_ms,
        "result": result,
    }


def validate_all_languages_tasks(
    model_path: Path,
    langs: list[str] | None = None,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    """모든 언어-태스크 조합을 검증한다.

    Args:
        model_path: .sbrain 모델 파일 경로
        langs: 검증할 언어 목록 (None이면 전체)
        tasks: 검증할 태스크 목록 (None이면 전체)

    Returns:
        dict: 전체 검증 결과 요약
    """
    langs = langs or list(SUPPORTED_LANGS)
    tasks = tasks or list(TASKS)

    results: list[dict[str, Any]] = []
    total = 0
    passed = 0
    failed = 0

    for lang in langs:
        # 언어 변경 시 새 엔진 인스턴스 생성
        lang_engine = LocalInferenceEngine(model_path=model_path, lang=lang)
        for task in tasks:
            total += 1
            result = validate_language_task(lang_engine, lang, task)
            results.append(result)
            if result["passed"]:
                passed += 1
            else:
                failed += 1

    summary: dict[str, Any] = {
        "model_path": str(model_path),
        "languages": langs,
        "tasks": tasks,
        "total_combinations": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 4) if total > 0 else 0.0,
        "results": results,
    }

    # 언어별 요약
    lang_summary: dict[str, dict[str, int]] = {}
    for r in results:
        lang_code = r["lang"]
        if lang_code not in lang_summary:
            lang_summary[lang_code] = {"passed": 0, "failed": 0, "total": 0}
        lang_summary[lang_code]["total"] += 1
        if r["passed"]:
            lang_summary[lang_code]["passed"] += 1
        else:
            lang_summary[lang_code]["failed"] += 1
    summary["language_summary"] = lang_summary

    # 태스크별 요약
    task_summary: dict[str, dict[str, int]] = {}
    for r in results:
        t = r["task"]
        if t not in task_summary:
            task_summary[t] = {"passed": 0, "failed": 0, "total": 0}
        task_summary[t]["total"] += 1
        if r["passed"]:
            task_summary[t]["passed"] += 1
        else:
            task_summary[t]["failed"] += 1
    summary["task_summary"] = task_summary

    return summary


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------


def print_summary(summary: dict[str, Any]) -> None:
    """검증 결과를 사람이 읽기 쉬운 형식으로 출력한다."""
    print("=" * 60)
    print("다언어 × 다중 태스크 검증 결과")
    print("=" * 60)
    print(f"모델: {summary['model_path']}")
    print(f"언어: {', '.join(summary['languages'])}")
    print(f"태스크: {', '.join(summary['tasks'])}")
    print("")
    print(f"총 조합 수: {summary['total_combinations']}")
    print(f"통과: {summary['passed']}")
    print(f"실패: {summary['failed']}")
    print(f"통과율: {summary['pass_rate'] * 100:.1f}%")
    print("")

    print("[언어별 요약]")
    for lang, stats in sorted(summary["language_summary"].items()):
        rate = (stats["passed"] / stats["total"] * 100) if stats["total"] > 0 else 0
        status = "✅" if stats["failed"] == 0 else "❌"
        print(
            f"  {status} {lang}: {stats['passed']}/{stats['total']} "
            f"({rate:.0f}%)"
        )

    print("")
    print("[태스크별 요약]")
    for task, stats in sorted(summary["task_summary"].items()):
        rate = (stats["passed"] / stats["total"] * 100) if stats["total"] > 0 else 0
        status = "✅" if stats["failed"] == 0 else "❌"
        print(
            f"  {status} {task}: {stats['passed']}/{stats['total']} "
            f"({rate:.0f}%)"
        )

    print("")
    print("[상세 결과]")
    for r in summary["results"]:
        status = "✅" if r["passed"] else "❌"
        err_str = f" | 오류: {r['errors']}" if r["errors"] else ""
        print(
            f"  {status} {r['lang']}/{r['task']} "
            f"({r['latency_ms']:.2f} ms){err_str}"
        )

    print("=" * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="다언어 × 다중 태스크 검증 스크립트"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/core_ability_coding_int4.sbrain"),
        help=".sbrain 모델 파일 경로",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=None,
        choices=SUPPORTED_LANGS,
        help="검증할 언어 (기본: 전체)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        choices=TASKS,
        help="검증할 태스크 (기본: 전체)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON 형식으로 출력",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="결과를 저장할 JSON 파일 경로",
    )
    args = parser.parse_args(argv)

    if not args.model.exists():
        print(f"오류: 모델 파일이 존재하지 않습니다: {args.model}", file=sys.stderr)
        return 1

    langs = [args.lang] if args.lang else None
    tasks = [args.task] if args.task else None

    summary = validate_all_languages_tasks(
        model_path=args.model,
        langs=langs,
        tasks=tasks,
    )

    if args.json:
        output_text = json.dumps(summary, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output_text, encoding="utf-8")
            print(f"\n결과 저장: {args.output}")
        else:
            print("\n" + output_text)
    else:
        print_summary(summary)

    # 실패가 있으면 종료 코드 1
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "validate_language_task",
    "validate_all_languages_tasks",
    "print_summary",
    "main",
]
