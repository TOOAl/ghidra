#!/usr/bin/env python3
"""Paired single-step research audit on exposed author training, no installation."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
from brain_engine.language_workshop_contrastive import RoleContrastView
from run_help_role_token_v5 import load_v2
from run_single_help_trial import digest_params


def losses(model,batch):
    role=state=0.
    for c in batch:
        h,_=model.loss_grad(c['text'],model.helper_question,c['helper'])
        r,_=model.loss_grad(c['text'],model.recipient_question,c['recipient'])
        s,_=model.state_loss_grad(c['text'],c['clause_state'])
        role+=.5*(h+r);state+=s
    return {'role':role/len(batch),'state':state/len(batch)}


def paired_step(cases,seed=7):
    train=[c for c in cases if c['split']=='train']
    if len(train)!=48:raise ValueError('expected 48 authored training cases')
    indices=np.random.default_rng(seed+100).integers(0,len(train),size=4)
    batch=[train[int(i)] for i in indices]
    rows=[]
    for contrast_weight in (0.,.25):
        model=HelpRoleTokenFilmModel(seed=seed)
        initial=digest_params(model)
        view=RoleContrastView(model,.3,contrast_weight)
        before=losses(model,batch)
        grads={k:np.zeros_like(v) for k,v in model.params.items()}
        for c in batch:
            _,g=view.joint_loss_grad(c['text'],c['helper'],c['recipient'],c['clause_state'])
            for k in grads:grads[k]+=g[k]/len(batch)
        AdamUpdates(model.params,rate=.003).apply(model.params,grads)
        after=losses(model,batch)
        rows.append({'contrast_weight':contrast_weight,'initial_sha256':initial,
                     'before':before,'after':after,
                     'delta':{key:after[key]-before[key] for key in before}})
    if rows[0]['initial_sha256']!=rows[1]['initial_sha256'] or rows[0]['before']!=rows[1]['before']:
        raise AssertionError('paired initialization mismatch')
    return {'origin':'authored_exposed_training_not_independent',
            'seed':seed,'batch_case_ids':[c['case_id'] for c in batch],
            'updates_per_arm':1,'weights_installed':False,'arms':rows}


def main():
    cases,manifest=load_v2()
    result=paired_step(cases)
    result['cases_sha256']=manifest['cases_sha256']
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
