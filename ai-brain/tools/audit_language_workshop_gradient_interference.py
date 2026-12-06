#!/usr/bin/env python3
"""Read-only first-order audit on authored training cases; no model update."""
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop import LanguageWorkshop
from brain_engine.help_inference_snapshot import load_snapshot
from brain_engine.language_workshop_gradient_audit import gradient_relation,shared_keys
from run_help_role_token_v5 import load_v2


def measure(model,cases):
    keys=shared_keys(model.params)
    records=[]
    for c in cases:
        h,r=c['helper'],c['recipient']
        _,hg=model.loss_grad(c['text'],model.helper_question,h)
        _,rg=model.loss_grad(c['text'],model.recipient_question,r)
        _,sg=model.state_loss_grad(c['text'],c['clause_state'])
        _,wh=model.loss_grad(c['text'],model.helper_question,r)
        _,wr=model.loss_grad(c['text'],model.recipient_question,h)
        base={k:.5*(hg[k]+rg[k]) for k in keys}
        extra={k:.125*(hg[k]-wh[k]+rg[k]-wr[k]) for k in keys} if h!=r else {
            k:0*base[k] for k in keys}
        combined={k:base[k]+extra[k] for k in keys}
        before=gradient_relation(base,sg,keys)
        after=gradient_relation(combined,sg,keys)
        addition=gradient_relation(extra,sg,keys)
        records.append({'case_id':c['case_id'], 'base_cosine':before['cosine'],
                        'combined_cosine':after['cosine'],
                        'extra_cosine':addition['cosine'],
                        'extra_to_base_norm':None if before['first_norm']==0 else
                            addition['first_norm']/before['first_norm']})
    return {'total':len(records),
            'base_opposed':sum(r['base_cosine'] is not None and r['base_cosine']<0 for r in records),
            'combined_opposed':sum(r['combined_cosine'] is not None and r['combined_cosine']<0 for r in records),
            'extra_opposed':sum(r['extra_cosine'] is not None and r['extra_cosine']<0 for r in records),
            'median_extra_to_base_norm':statistics.median(r['extra_to_base_norm'] for r in records
                if r['extra_to_base_norm'] is not None), 'rows':records}


def main():
    root=Path(__file__).resolve().parents[1]
    status=LanguageWorkshop(root).status()
    if status['status']!='complete' or not status.get('restored_receipt'):
        raise SystemExit('validated restored baseline receipt required')
    baseline_folder=root/'state/language_understanding/workshop_runs'/status['id']
    baseline=json.loads((baseline_folder/'result.json').read_text())['conditions'][0]
    candidate_folder=root/'state/language_understanding/principle_trials/role_contrast_seed7_v1'
    candidate=json.loads((candidate_folder/'result.json').read_text())
    if candidate['status']!='complete' or candidate.get('reloaded_replay') is not True:
        raise SystemExit('no complete replayed candidate trial')
    import hashlib
    snapshot=candidate_folder/'contrast.npz'
    if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=candidate['snapshot_sha256']:
        raise SystemExit('candidate snapshot hash mismatch')
    cases,_=load_v2()
    train=[c for c in cases if c['split']=='train']
    for label,path in [('baseline',baseline_folder/baseline['snapshot']['filename']),
                       ('contrast',snapshot)]:
        model,_=load_snapshot(path)
        print(json.dumps({'condition':label,'origin':'authored_training_local_gradient_only',
                          **measure(model,train)},ensure_ascii=False))


if __name__=='__main__':main()
