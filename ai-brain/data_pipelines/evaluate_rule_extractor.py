"""
규칙 기반 추출기 빠른 평가 (Rule Extractor Evaluation)

훈련 없이 순수 규칙만으로 변수 추출 성능을 측정합니다.
즉시 실행 가능, 결과 즉시 확인.

실행 방법:
    python evaluate_rule_extractor.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from brain_engine.hybrid_rule_neural import RuleBasedExtractor


_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "annotated"


def load_items(lang: str) -> list[dict]:
    path = _DATA_DIR / f"{lang}_high_quality.jsonl"
    items = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def evaluate_rule_extractor() -> None:
    extractor = RuleBasedExtractor()

    # 언어별 명시적 변수 매핑 (규칙이 커버할 변수)
    explicit_vars = {
        "ko": ["시간", "장소", "행위자", "수단"],
        "en": ["time", "place", "actor", "means"],
        "zh": ["시간", "지점", "행위자", "수단"],
        "ja": ["시간", "장소", "행동자", "수단"],
        "ru": ["время", "место", "актер", "средство"],
    }

    # 한국어 변수명 매핑 (평가용)
    var_display = {
        "ko": {"시간": "시간", "장소": "장소", "행위자": "행위자", "수단": "수단"},
        "en": {"time": "시간", "place": "장소", "actor": "행위자", "means": "수단"},
        "zh": {"时间": "시간", "장소": "장소", "행위자": "행위자", "수단": "수단"},
        "ja": {"時間": "시간", "場所": "장소", "행동자": "행위자", "수단": "수단"},
        "ru": {"время": "시간", "место": "장소", "актер": "행위자", "사전소": "수단"},
    }

    print("=" * 70)
    print("📋 규칙 기반 추출기 평가 (훈련 불필요)")
    print("=" * 70)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_support = 0

    for lang in ("ko", "en", "zh", "ja", "ru"):
        items = load_items(lang)
        if not items:
            print(f"\n{lang.upper()}: 데이터 없음")
            continue

        print(f"\n--- {lang.upper()} ---")

        lang_tp = lang_fp = lang_fn = lang_support = 0

        for item in items:
            text = item.get("text", "")
            variables = item.get("variables", {})
            rule_result = extractor.extract(text, lang)

            target_vars = explicit_vars.get(lang, [])

            for var_name in target_vars:
                # 정답
                va = variables.get(var_name, {})
                # 러시아어 원본 키 확인
                if va.get("value") is None and lang == "ru":
                    ru_map = {"время": "시간", "место": "장소", "ак터": "행위자", "средство": "수단"}
                    ru_key = ru_map.get(var_name, var_name)
                    va_ru = variables.get(ru_key, {})
                    if va_ru.get("value") is not None:
                        va = va_ru

                gt_has = va.get("value") is not None
                if gt_has:
                    lang_support += 1
                    total_support += 1

                # 예측
                pred_value, pred_conf = rule_result.get(var_name, (None, 0.0))
                pred_has = pred_value is not None and pred_conf >= 0.5

                if pred_has and gt_has:
                    lang_tp += 1
                    total_tp += 1
                elif pred_has and not gt_has:
                    lang_fp += 1
                    total_fp += 1
                elif not pred_has and gt_has:
                    lang_fn += 1
                    total_fn += 1

        precision = lang_tp / (lang_tp + lang_fp) if (lang_tp + lang_fp) > 0 else 0.0
        recall = lang_tp / (lang_tp + lang_fn) if (lang_tp + lang_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"  지원 변수: {', '.join(target_vars)}")
        print(f"  정답 존재: {lang_support}개")
        print(f"  Precision: {precision:.3f} ({lang_tp}TP / {lang_tp + lang_fp})")
        print(f"  Recall:    {recall:.3f} ({lang_tp}TP / {lang_tp + lang_fn})")
        print(f"  F1:        {f1:.3f}")

    # 전체 요약
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n" + "=" * 70)
    print("📊 규칙 기반 추출기 전체 요약 (명시적 변수만)")
    print("=" * 70)
    print(f"  정답 존재 (Support): {total_support}개")
    print(f"  Precision: {precision:.3f} ({total_tp}TP / {total_tp + total_fp})")
    print(f"  Recall:    {recall:.3f} ({total_tp}TP / {total_tp + lang_fn if False else total_tp + total_fn})")
    print(f"  F1:        {f1:.3f}")
    print()
    print("💡 해석:")
    print("  - 규칙 기반은 명시적 변수(시간, 장소, 행위자, 수단)에서 높은 정밀도")
    print("  - 추상적 변수(목적, 조건, 결과)는 규칙이 커버하지 않음 → 신경망 필요")
    print("  - 하이브리드: 규칙으로 명시적 변수, 신경망으로 추상적 변수 처리")


if __name__ == "__main__":
    evaluate_rule_extractor()
