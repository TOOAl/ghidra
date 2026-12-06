#!/usr/bin/env python3
"""Public development comparison. Never overwrite original baseline."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_interpretation import interpret
from brain_engine.availability_context import interpret_context
from run_understanding_probe import ROOT, predict, evaluate


def main():
    inputs = ROOT / 'evaluation/understanding_probe_inputs.json'
    refs = ROOT / 'evaluation/understanding_probe_references.json'
    cases = json.loads(inputs.read_text())
    # Predictions are computed before the evaluator reads references.
    original = predict(cases)
    experimental = []
    for item, before in zip(cases, original):
        interpretation = interpret(item['text'])
        experimental.append({**before, 'scope': interpretation['scope'] if before['scope'] == 'unknown' else before['scope'],
                             'experimental_interpretation': interpretation})
    contextual = []
    for item, before in zip(cases, experimental):
        interpretation = interpret_context(item['text'], item['context'])
        # Unsupported nonempty context must not be discarded by fallback.
        scope = interpretation['scope'] if item['context'] else before['scope']
        contextual.append({**before, 'scope': scope,
                           'context_used': interpretation['context_used'],
                           'context_interpretation': interpretation})
    references = json.loads(refs.read_text())
    context_report = evaluate(cases,contextual,references)
    context_report['context_combination_implemented'] = True
    context_report['context_combination_scope'] = 'limited_explicit_correction_grammar'
    report = {'status':'public_development_comparison_pending_user_review',
              'baseline':evaluate(cases,original,references),
              'experimental':evaluate(cases,experimental,references),
              'contextual':context_report,
              'limits':['No production integration', 'U03 is a development case, not holdout',
                        'Scope cues and clocks remain a finite grammar',
                        'Only explicit closed-grammar context correction; no purpose inference, planning or learning'],
              'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [inputs,refs,Path(__file__),ROOT/'brain_engine/availability_interpretation.py',ROOT/'brain_engine/availability_context.py',ROOT/'brain_engine/availability_language.py',ROOT/'tools/run_understanding_probe.py']}}
    (ROOT/'evaluation/AVAILABILITY_CONTEXT_COMPARISON.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Public draft-label matches: baseline',report['baseline']['scope_matches_draft'],
          'experimental',report['experimental']['scope_matches_draft'],'contextual',report['contextual']['scope_matches_draft'],'of',len(cases))


if __name__=='__main__':
    main()
