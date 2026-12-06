"""
2단계: NLI 검증 - 인터넷 불필요 버전 (12살 아이도 쉽게 따라 하기)

원문과 Teacher AI 번역이 같은 뜻인지 확인합니다.
Hugging Face 모델 다운로드 없이, 단순 텍스트 유사도로 검증합니다.

실행 방법:
    python run_nli_simple.py
"""

import json
import difflib
from pathlib import Path


def text_similarity(a: str, b: str) -> float:
    """
    두 문자열의 유사도를 0~1 사이로 반환합니다.
    1.0에 가까울수록 같은 뜻일 확률이 높습니다.
    """
    return difflib.SequenceMatcher(None, a, b).ratio()


def check_translation(original: str, translation: str, threshold: float = 0.7):
    """
    원문과 번역을 비교해서 "같은 뜻"인지 확인합니다.

    Returns:
        (label, score): label in {"같은 뜻", "다른 뜻", "모름"},
                        score는 유사도 (0~1)
    """
    score = text_similarity(original, translation)

    if score >= threshold:
        label = "같은 뜻"
    elif score >= 0.4:
        label = "모름"
    else:
        label = "다른 뜻"

    return label, score


def main():
    print("=" * 50)
    print("🔍 NLI 검증 - 번역이 맞는지 확인하기 (단순 유사도 버전)")
    print("=" * 50)

    # 입력 파일 확인
    input_file = "nli_input.jsonl"
    output_file = "verified_output.jsonl"

    if not Path(input_file).exists():
        print(f"❌ 파일을 찾을 수 없어요: {input_file}")
        print("")
        print("먼저 nli_input.jsonl 파일이 같은 폴더에 있는지 확인해 주세요.")
        return

    # 데이터 읽기
    items = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    print(f"📄 검증할 문장 수: {len(items)}개")
    print()

    # 각 문장 검증
    passed = 0
    rejected = 0
    results = []

    for item in items:
        item_id = item.get("item_id", "?")
        original = item.get("premise", "")
        translation = item.get("hypothesis", "")
        language = item.get("language", "?")

        print(f"검증 중: {item_id} ({language})")

        label, score = check_translation(original, translation, threshold=0.7)
        is_correct = label == "같은 뜻"

        result = {
            "item_id": item_id,
            "premise": original,
            "hypothesis": translation,
            "language": language,
            "entailment_label": label,
            "entailment_score": round(score, 4),
            "is_entailed": is_correct,
            "method": "simple_similarity",
        }
        results.append(result)

        if is_correct:
            passed += 1
            print(f"  ✅ 통과: {label} (유사도: {score:.2f})")
        else:
            rejected += 1
            print(f"  ❌ 제거: {label} (유사도: {score:.2f})")

    # 결과 저장
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print()
    print("=" * 50)
    print("🎉 검증 완료!")
    print(f"  ✅ 통과: {passed}개")
    print(f"  ❌ 제거: {rejected}개")
    print(f"  통과율: {passed / len(items) * 100:.1f}%")
    print(f"  결과 파일: {output_file}")
    print("=" * 50)
    print()
    print("💡 참고: 이 버전은 단순 문자열 유사도를 사용합니다.")
    print("   더 정확한 검증을 원하면 NLI 모델 (mDeBERTa 등)을 사용하세요.")


if __name__ == "__main__":
    main()
