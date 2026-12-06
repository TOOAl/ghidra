#!/usr/bin/env python3
"""연구용: 독립 검토 완료 후 정확도 측정 프레임워크.

이 코드는 독립 검토자의 정답 라벨이 확보된 후에만 사용 가능하다.
현재는 정답 라벨이 0건이므로 실제 측정은 수행할 수 없다.
"""
import json
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.multi_event_context_probe import MultiEventContextProbe


def load_gold_labels(path: Path) -> list[dict]:
    """독립 검토자가 확정한 정답 라벨을 로드한다."""
    if not path.exists():
        raise FileNotFoundError(f'금 표준 라벨 파일이 존재하지 않음: {path}')
    return json.loads(path.read_text())


def measure_event_extraction(probe, gold_labels: list[dict]) -> dict:
    """사건 추출의 정밀도·재현율·F1을 측정한다."""
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for label in gold_labels:
        text = label['text']
        question = label.get('question', '')
        expected_events = label.get('expected_event_ids', [])

        probe_result = probe.probe(text, question)
        predicted_events = [e.event_id for e in probe_result.events]

        # 이벤트 ID 매칭 (연구용 단순화)
        tp = len(set(predicted_events) & set(expected_events))
        fp = len(set(predicted_events) - set(expected_events))
        fn = len(set(expected_events) - set(predicted_events))

        true_positives += tp
        false_positives += fp
        false_negatives += fn

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def measure_question_target(probe, gold_labels: list[dict]) -> dict:
    """질문 표적 일치율을 측정한다."""
    total = 0
    correct = 0

    for label in gold_labels:
        text = label['text']
        question = label.get('question', '')
        expected_target = label.get('expected_target_event_id')

        probe_result = probe.probe(text, question)
        predicted_target = probe_result.question_target.target_event_id

        total += 1
        if predicted_target == expected_target:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0
    return {'total': total, 'correct': correct, 'accuracy': accuracy}


def measure_abstention(probe, gold_labels: list[dict]) -> dict:
    """보류 동작을 측정한다 (환각 관련 핵심 지표)."""
    should_abstain_correct = 0
    should_abstain_total = 0
    should_not_abstain_but_did = 0  # 잘못된 보류 (거짓 보류)
    should_abstain_but_did_not = 0  # 잘못된 확답 (환각)

    for label in gold_labels:
        text = label['text']
        question = label.get('question', '')
        expected_abstain = label.get('expected_abstain', False)

        probe_result = probe.probe(text, question)

        if expected_abstain:
            should_abstain_total += 1
            if probe_result.abstain:
                should_abstain_correct += 1
            else:
                should_abstain_but_did_not += 1  # 환각: 보류해야 했는데 확답함
        else:
            if probe_result.abstain:
                should_not_abstain_but_did += 1  # 거짓 보류

    correct_abstention_rate = should_abstain_correct / should_abstain_total if should_abstain_total > 0 else 0.0
    hallucination_rate = should_abstain_but_did_not / should_abstain_total if should_abstain_total > 0 else 0.0
    false_abstention_rate = should_not_abstain_but_did / (len(gold_labels) - should_abstain_total) if (len(gold_labels) - should_abstain_total) > 0 else 0.0

    return {
        'should_abstain_total': should_abstain_total,
        'correct_abstention_rate': correct_abstention_rate,
        'hallucination_rate': hallucination_rate,
        'false_abstention_rate': false_abstention_rate,
    }


def measure_category_performance(probe, gold_labels: list[dict]) -> dict:
    """카테고리별 성능을 측정한다."""
    categories = Counter(label.get('category', 'unknown') for label in gold_labels)
    results = {}

    for category in categories:
        category_labels = [l for l in gold_labels if l.get('category') == category]
        target_result = measure_question_target(probe, category_labels)
        abstention_result = measure_abstention(probe, category_labels)
        results[category] = {
            'count': len(category_labels),
            'target_accuracy': target_result['accuracy'],
            'correct_abstention_rate': abstention_result['correct_abstention_rate'],
            'hallucination_rate': abstention_result['hallucination_rate'],
        }

    return results


def main():
    gold_path = Path('evaluation/sealed_test_gold_labels.json')
    if not gold_path.exists():
        print('금 표준 라벨 파일이 존재하지 않음:', gold_path)
        print('독립 검토가 완료된 후에 이 파일을 생성해야 함.')
        return

    probe = MultiEventContextProbe(seed=0)
    gold_labels = load_gold_labels(gold_path)

    event_result = measure_event_extraction(probe, gold_labels)
    target_result = measure_question_target(probe, gold_labels)
    abstention_result = measure_abstention(probe, gold_labels)
    category_result = measure_category_performance(probe, gold_labels)

    output = {
        'total_items': len(gold_labels),
        'event_extraction': event_result,
        'question_target': target_result,
        'abstention': abstention_result,
        'category_performance': category_result,
        'measurement_date': '2026-11-20',
        'independent_review_completed': True,
    }

    output_path = Path('state/language_understanding/accuracy_measurement.json')
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print('정확도 측정 완료:', output_path)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
