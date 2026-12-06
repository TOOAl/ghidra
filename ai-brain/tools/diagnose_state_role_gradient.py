#!/usr/bin/env python3
"""Local first-order gradient diagnosis, not a causal explanation by itself."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_inference_snapshot import load_snapshot


def gradient_relation(role_grad,state_grad,keys):
    dot=sum(float(np.sum(role_grad[k]*state_grad[k])) for k in keys)
    rn=np.sqrt(sum(float(np.sum(role_grad[k]**2)) for k in keys))
    sn=np.sqrt(sum(float(np.sum(state_grad[k]**2)) for k in keys))
    return {'dot':dot,'cosine':dot/(rn*sn) if rn and sn else None,
            'role_norm':float(rn),'state_norm':float(sn)}


def diagnose():
    data_path=ROOT/'state/language_understanding/single_help_trial02/cases.json'
    data=[c for c in json.loads(data_path.read_text()) if c['split']=='train']
    base=ROOT/'state/language_understanding/forge_state_weight_snapshots_20261108'
    run=json.loads((base/'result.json').read_text())
    if run['status']!='complete' or hashlib.sha256(data_path.read_bytes()).hexdigest()!=run['cases_sha256']:
        raise ValueError('trial data mismatch')
    summaries={}
    for condition in run['conditions']:
        snapshot=base/condition['snapshot']['filename']
        if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=condition['snapshot']['sha256']:
            raise ValueError('snapshot mismatch')
        model,_=load_snapshot(snapshot)
        keys=[k for k in model.params if k=='embedding' or k.startswith(('f_','b_'))]
        observed=[]
        for case in data:
            text=case['text']
            _,helper=model.loss_grad(text,model.helper_question,case['helper'])
            _,recipient=model.loss_grad(text,model.recipient_question,case['recipient'])
            _,state=model.state_loss_grad(text,case['clause_state'])
            role={k:.5*(helper[k]+recipient[k]) for k in keys}
            observed.append(gradient_relation(role,state,keys))
        negative=sum(r['dot']<0 for r in observed)
        summaries[str(condition['state_weight'])]={
            'training_cases':len(observed),'negative_shared_gradient_dot_cases':negative,
            'mean_cosine':float(np.mean([r['cosine'] for r in observed if r['cosine'] is not None])),
            'mean_role_norm':float(np.mean([r['role_norm'] for r in observed])),
            'mean_state_norm':float(np.mean([r['state_norm'] for r in observed])),
            'mean_weighted_state_to_role_norm_ratio':float(np.mean([
                condition['state_weight']*r['state_norm']/r['role_norm']
                for r in observed if r['role_norm']]))}
    return {'shared_parameters':keys,'summaries':summaries,
            'first_order_only':True,'causal_effect_established':False}


if __name__=='__main__':
    print(json.dumps(diagnose(),ensure_ascii=False,indent=2))
