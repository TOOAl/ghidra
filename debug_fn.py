#!/usr/bin/env python3
"""엔결과/러·중 목적·결과 FN 상세 디버그."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai-brain'))
from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS, _partial_match, _extract_values, VAR_TYPES
from brain_engine.unsupervised_evaluation_infrastructure import SituationVariableExtractor

extractor = SituationVariableExtractor()

def show(lang, vt, max_show=40):
    print(f"\n{'='*90}")
    print(f"{lang.upper()} {vt} - FN/미인정 케이스")
    print('='*90)
    count = 0
    for i, tc in enumerate(MULTILINGUAL_CORPUS[lang]):
        binding = extractor.bind_variables(tc.text, language=lang)
        gt_list = list(tc.ground_truth.get(vt, []))
        pred_list = list(_extract_values(binding, vt))
        recognized = any(_partial_match(v, p) for v in gt_list for p in pred_list)
        if not gt_list:
            continue
        if not recognized:
            count += 1
            print(f"  Case {i+1}: {tc.text[:85]}")
            print(f"    GT {vt}: {gt_list}")
            print(f"    PRED {vt}: {pred_list}")
            if count >= max_show:
                print(f"    ... (총 {count}건 이상, 더 이상 출력 생략)")
                break
    print(f"  >> {lang} {vt} 미인정 케이스 수(최대 {max_show}까지 출력): {count}")

for lang, vt in [('en','결과'), ('en','목적'), ('ru','목적'), ('ru','결과'), ('ru','행위자'),
                 ('zh','목적'), ('zh','결과'), ('zh','장소')]:
    show(lang, vt)
