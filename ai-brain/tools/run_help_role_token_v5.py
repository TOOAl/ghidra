#!/usr/bin/env python3
"""V5 exact-role-token MeanQ+FiLM on v2 data. Opt-in only; not semantic understanding."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot
from run_single_help_trial import run_condition
from analyze_single_help_role_collapse import cosine


class FilmTrainingView:
    def __init__(self,model,include_state,state_weight=1.0):
        self.model=model;self.params=model.params
        self.include_state=include_state;self.state_weight=state_weight
    def predict_components(self,text):return self.model.predict_components(text)
    def joint_loss_grad(self,text,h,r,s):
        if self.include_state:
            return self.model.joint_loss_grad(text,h,r,s,state_weight=self.state_weight)
        # role-only: average of two role losses, no state
        hl,hg=self.model.loss_grad(text,self.model.helper_question,h)
        rl,rg=self.model.loss_grad(text,self.model.recipient_question,r)
        grads={k:.5*(hg[k]+rg[k]) for k in self.model.params}
        return .5*(hl+rl),grads


def role_pair_metrics(section,cases):
    lookup={c['case_id']:c for c in cases};correct=0;same=0
    for pred in section['predictions']:
        target=lookup[pred['case_id']]
        correct+=pred['helper']==target['helper'] and pred['recipient']==target['recipient']
        same+=pred['helper']==pred['recipient']
    return {'role_pair_correct':int(correct),'same_role_spans':int(same),'total':len(section['predictions'])}


def film_sensitivity(model,text):
    a,ac=model.forward(text,model.helper_question)
    b,bc=model.forward(text,model.recipient_question)
    def probs(x):
        z=np.exp(x[:-1]-x[:-1].max());return z/z.sum()
    return {'full_tv':float(.5*np.abs(np.exp(a)-np.exp(b)).sum()),
            'nonnull_tv':float(.5*np.abs(probs(a)-probs(b)).sum()) if ac['pairs'] else None,
            'argmax_equal':bool(a.argmax()==b.argmax())}


def verify_roundtrip(path,model,text):
    loaded,meta=load_snapshot(path)
    if loaded.predict_components(text)!=model.predict_components(text):raise AssertionError('snapshot prediction mismatch')
    if film_sensitivity(loaded,text)!=film_sensitivity(model,text):raise AssertionError('snapshot sensitivity mismatch')
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'inference_roundtrip_exact_on_probe':True}


def load_v2():
    path=ROOT/'state/language_understanding/single_help_trial02/cases.json'
    cases=json.loads(path.read_text())
    manifest=json.loads((path.parent/'manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['cases_sha256']:raise ValueError('v2 dataset hash mismatch')
    return cases,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-comparison',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();cases,manifest=load_v2()
    config={'seed':7,'updates_per_condition':80,'batch_size':4,'learning_rate':.003,'total_wall_seconds':600}
    conditions=[('V5-Role',False,1.0),('V5-Joint',True,0.3)]
    if not args.execute_comparison:
        print(json.dumps({'status':'prepared_not_executed','conditions':[c[0] for c in conditions],
                          'config':config,'max_updates':160,'max_training_exposures':640,'rows':len(cases)},indent=2));return
    if args.output is None:parser.error('--output required')
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report={'status':'incomplete','execution_opt_in':True,'config':config,'conditions':[],
        'semantic_certified':False,'comparison_claims_eligible':False,
        'change':'Learned exact-prompt role-context tokens + MeanQ pooling + FiLM + v2 data; 80 updates/condition',
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'tools/run_single_help_trial.py',ROOT/'tools/analyze_single_help_role_collapse.py',
             ROOT/'state/language_understanding/single_help_trial02/cases.json',
             ROOT/'brain_engine/gradient_updates.py',ROOT/'brain_engine/help_role_token_film_model.py',
             ROOT/'brain_engine/help_meanq_film_model.py',ROOT/'brain_engine/help_film_model.py']}}
    def save():
        report['elapsed_seconds']=time.monotonic()-start
        temp=args.output/'result.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');os.replace(temp,args.output/'result.json')
    def guard():
        if time.monotonic()-start>=600:raise TimeoutError('cooperative v4 wall cap')
    model=None;entry=None;save()
    try:
        for cid,include_state,state_weight in conditions:
            guard()
            model=HelpRoleTokenFilmModel(seed=7)
            entry={'id':cid,'state_supervised':include_state,'state_weight':state_weight,
                   'parameter_count':sum(v.size for v in model.params.values()),'training':{},'snapshots':{}}
            report['conditions'].append(entry)
            def snapshot(tag):
                path=args.output/(cid+'_'+tag+'.npz')
                save_snapshot(path,model,provenance={'condition':cid,'stage':tag,'include_state_loss':include_state,
                    'state_weight':state_weight,'updates':entry['training'].get('updates_completed',0),
                    'dataset_sha256':manifest['cases_sha256']})
                entry['snapshots'][tag]=verify_roundtrip(path,model,cases[0]['text']);save()
            def sensitivity():
                rows=[]
                for c in cases:
                    guard()
                    hp,hc=model.forward(c['text'],model.helper_question)
                    rp,rc=model.forward(c['text'],model.recipient_question)
                    hi=hc['pairs'].index(tuple(c['helper']));ri=hc['pairs'].index(tuple(c['recipient']))
                    _,hg=model.loss_grad(c['text'],model.helper_question,c['helper'])
                    _,rg=model.loss_grad(c['text'],model.recipient_question,c['recipient'])
                    rows.append({'case_id':c['case_id'],'sensitivity':film_sensitivity(model,c['text']),
                        'helper_query_helper_minus_recipient_logp':float(hp[hi]-hp[ri]),
                        'recipient_query_helper_minus_recipient_logp':float(rp[hi]-rp[ri]),
                        'encoder_gradient_cosine':cosine(hg,rg,[k for k in hg if k=='embedding' or k.startswith(('f_','b_'))])})
                return rows
            snapshot('initial');entry['sensitivity_before']=sensitivity();save()
            def progress(result):
                result['condition']=cid
                entry['training']=result;save()
            run_condition(FilmTrainingView(model,include_state,state_weight),cases,'full',config,guard,progress)
            snapshot('final');entry['sensitivity_after']=sensitivity()
            entry['role_pair_metrics']={stage:{split:role_pair_metrics(entry['training'][stage][split],cases)
                for split in ['train','development']} for stage in ['before','after']};save()
        report['status']='complete'
        report['comparison_claims_eligible']=True
    except (TimeoutError,FloatingPointError,KeyboardInterrupt) as exc:
        report['stop_reason']=type(exc).__name__+': '+str(exc)
        if model is not None and entry is not None and entry['training'].get('updates_completed',0)>0 and 'final' not in entry['snapshots']:
            snapshot('partial')
    finally:save()
    print(json.dumps({'status':report['status'],'output':str(args.output/'result.json')}))
    if report['status']!='complete':raise SystemExit(2)


if __name__=='__main__':main()
