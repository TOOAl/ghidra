#!/usr/bin/env python3
"""Reject transfer of a previously trained synthetic focus student on stored metrics.

Does not execute the model or validate correctness of the source labels.
"""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def inspect(path=None):
    path=Path(path) if path else ROOT/'state/language_understanding/question_focus_abstention01/results.json'
    data=json.loads(path.read_text())
    runs=data['runs']
    if not runs or any('development' not in r.get('metrics',{}) for r in runs):
        raise ValueError('incomplete runs')
    outcomes={str(r['seed'])+'_'+r['arm']:r['metrics']['development']['paired_both_correct'] for r in runs}
    if any(type(v) not in (float,int) or not 0<=v<=1 for v in outcomes.values()):
        raise ValueError('invalid measurement')
    return {'source':'existing_authored_synthetic_results','paired_both_correct':outcomes,
            'independent_labels_verified':False,'new_context_questions_scored':False,
            'eligible_for_question_target_transfer':False,
            'reason':'no independent validation or source-rights approval; no new task accuracy'}

if __name__=='__main__':print(json.dumps(inspect(),ensure_ascii=False,indent=2))
