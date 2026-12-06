#!/usr/bin/env python3
"""GT vs 예측 상세 비교: 언어/변수별 FP/FN 케이스 dump."""
import sys, os
sys.path.insert(0, '/home/user/ghidra/ai-brain')
from brain_engine.unsupervised_evaluation_infrastructure import SituationVariableExtractor
from brain_engine.multilingual_corpus_evaluation import VAR_TYPES
from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS, _match_score

extractor = SituationVariableExtractor()

for lang in ['ko', 'en', 'zh', 'ja', 'ru']:
    print('=' * 100)
    print(f'### {lang.upper()}')
    for tc in MULTILINGUAL_CORPUS[lang]:
        binding = extractor.bind_variables(tc.text, language=lang)
        for vt in VAR_TYPES:
            gt = list(tc.ground_truth.get(vt, []))
            pred = getattr(binding, vt)
            matched_gt = set()
            matched_pred = set()
            for gi, g in enumerate(gt):
                for pi, p in enumerate(pred):
                    _, score = _match_score(g, p, lang)
                    if score > 0:
                        matched_gt.add(gi); matched_pred.add(pi)
            fn = [g for gi, g in enumerate(gt) if gi not in matched_gt]
            fp = [p for pi, p in enumerate(pred) if pi not in matched_pred]
            if fn or fp:
                print(f'--- [{vt}] {tc.description}')
                print(f'    TEXT: {tc.text}')
                print(f'    GT:   {gt}')
                print(f'    PRED: {pred}')
                if fn: print(f'    FN:   {fn}')
                if fp: print(f'    FP:   {fp}')
