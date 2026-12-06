#!/usr/bin/env python3
"""Frozen author-case audit of supplied frame grounding."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.cross_language_nuance import compare_supplied_frames

SHA='ba5d06e8e2d8cb58eafac665b25473feb55c815255d966a848bc9bd1c27f2c5b'


def audit(grounded=None):
    p=ROOT/'evaluation/cross_language_frame_grounding_dev_v1.json'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:
        raise ValueError('frozen author suite changed')
    cases=json.loads(p.read_text())['cases']
    if len(cases)!=6 or len({c['id'] for c in cases})!=6:raise ValueError('suite inventory mismatch')
    rows=[]
    for c in cases:
        r=grounded(c) if grounded else compare_supplied_frames(c['ko_frame'],c['en_frame'],c['python'])
        accepted=r.get('decision')=='text_core_aligned' and r.get('code_operation')=='supported_under_ast_subset'
        rows.append({'id':c['id'],'gold_accept':c['gold_accept'],'accepted':accepted,'decision':r['decision']})
    return {'origin':'author_exposed_development_not_independent','total':len(rows),
            'accepted':sum(x['accepted'] for x in rows),
            'unsupported_accepts':sum(x['accepted'] and not x['gold_accept'] for x in rows),
            'answerable_held':sum(not x['accepted'] and x['gold_accept'] for x in rows),'rows':rows}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
