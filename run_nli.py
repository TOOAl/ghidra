"""
2단계: NLI 검증 - 아주 쉽게 따라 하기

실행 방법:
    python run_nli.py

이 프로그램은 원문과 Teacher AI 번역을 비교해서,
번역이 맞는지 틀린지 확인합니다.
"""

import json
import sys
from pathlib import Path

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    print("❌ 필요한 라이브러리가 없어요!")
    print("")
    print("아래 명령어로 설치해 주세요:")
    print("  pip install transformers torch")
    print("")
    sys.exit(1)


def load_model():
    """NLI 모델을 불러오는 함수"""
    model_name = "mDeBERTa-v3-mnli-xnli"
    print(f"모델을 불러오는 중... {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    print("✅ 모델 로드 완료!")
    return tokenizer, model


def check_translation(tokenizer, model, original, translation):
    """
    원문과 번역을 비교해서 "같은 뜻"인지 확인하는 함수
    """
    # 원문과 번역을 모델에 입력
    inputs = tokenizer(
        original,
        translation,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)

    # entailment(같은 뜻) 확률 (인덱스 2)
    entailment_prob = probs[0][2].item()
    predicted = probs.argmax().item()

    # 라벨 이름
    labels = ["다른 뜻", "모름", "같은 뜻"]
    label = labels[predicted] if predicted < 3 else "모름"

    return label, entailment_prob


def main():
    print("=" * 50)
    print("🔍 NLI 검증 - 번역이 맞는지 확인하기")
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

    # 모델 로드
    tokenizer, model = load_model()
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

        label, score = check_translation(tokenizer, model, original, translation)
        is_correct = label == "같은 뜻" and score >= 0.7

        result = {
            "item_id": item_id,
            "premise": original,
            "hypothesis": translation,
            "language": language,
            "entailment_label": label,
            "entailment_score": round(score, 4),
            "is_entailed": is_correct,
        }
        results.append(result)

        if is_correct:
            passed += 1
            print(f"  ✅ 통과: {label} (확신도: {score:.2f})")
        else:
            rejected += 1
            print(f"  ❌ 제거: {label} (확신도: {score:.2f})")

    # 결과 저장
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print()
    print("=" * 50)
    print("🎉 검증 완료!")
    print(f"  ✅ 통과: {passed}개")
    print(f"  ❌ 제거: {rejected}개")
    print(f"  결과 파일: {output_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()
