#!/usr/bin/env python3
"""영어 목적 추출 케이스별 TP/FP/FN 디버그 분석."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai-brain'))
from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS, _partial_match, _extract_values
from brain_engine.unsupervised_evaluation_infrastructure import SituationVariableExtractor

extractor = SituationVariableExtractor()

print("=" * 90)
print("ENGLISH PURPOSE - 케이스별 상세 분석")
print("=" * 90)

for i, tc in enumerate(MULTILINGUAL_CORPUS['en']):
    binding = extractor.bind_variables(tc.text, language='en')
    gt_list = list(tc.ground_truth.get('목적', []))
    pred_list = list(_extract_values(binding, '목적'))

    matched_gt = set()
    matched_pred = set()
    for gi, g in enumerate(gt_list):
        for pi, p in enumerate(pred_list):
            if _partial_match(g, p):
                matched_gt.add(gi)
                matched_pred.add(pi)

    fn_list = [gt_list[gi] for gi in range(len(gt_list)) if gi not in matched_gt]
    fp_list = [pred_list[pi] for pi in range(len(pred_list)) if pi not in matched_pred]
    tp_list = [gt_list[gi] for gi in matched_gt]

    print(f"\n--- Case {i+1}: {tc.text[:90]}")
    if gt_list:
        print(f"  GT 목적: {gt_list}")
    if pred_list:
        print(f"  PRED 목적: {pred_list}")
    if tp_list:
        print(f"  TP: {tp_list}")
    if fn_list:
        print(f"  FN (missed): {fn_list}")
    if fp_list:
        print(f"  FP (false): {fp_list}")
