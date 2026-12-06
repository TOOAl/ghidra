#!/usr/bin/env python3
"""V2 data-fix comparison: train includes both orders. Opt-in execution only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_comparison_model import HelpComparisonModel,question_sensitivity
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot
from run_single_help_trial import run_condition
from analyze_single_help_role_collapse import cosine


class TrainingView:
    def __init__(self,model,include_state,state_weight=1.0):
        self.model=model;self.params=model.params
        self.include_state=include_state;self.state_weight=state_weight
    def predict_components(self,text):return self.model.predict_components(text)
    def joint_loss_grad(self,text,h,r,s):
        return self.model.comparison_loss_grad(text,h,r,s,include_state=self.include_state,state_weight=self.state_weight)


def role_pair_metrics(section,cases):
    lookup={c['case_id']:c for c in cases};correct=0;same=0
    for pred in section['predictions']:
        target=lookup[pred['case_id']]
        correct+=pred['helper']==target['helper'] and pred['recipient']==target['recipient']
        same+=pred['helper']==pred['recipient']
    return {'role_pair_correct':int(correct),'same_role_spans':int(same),'total':len(section['predictions'])}


def verify_roundtrip(path,model,text):
    loaded,meta=load_snapshot(path)
    if loaded.predict_components(text)!=model.predict_components(text):raise AssertionError('snapshot prediction mismatch')
    for role in ['helper','recipient']:
        if question_sensitivity(loaded,text,role)!=question_sensitivity(model,text,role):raise AssertionError('snapshot sensitivity mismatch')
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'inference_roundtrip_exact_on_probe':True}


def load_v2():
    path=ROOT/'state/language_understanding/single_help_trial02/cases.json'
    cases=json.loads(path.read_text())
    manifest=json.loads((path.parent/'manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['cases_sha256']:raise ValueError('v2 dataset hash mismatch')
    train=[c for c in cases if c['split']=='train']
    dev=[c for c in cases if c['split']=='observed_development']
    if len(train)!=48 or len(dev)!=24:raise ValueError('v2 split counts wrong')
    # verify train has both orders
    if sum(1 for c in train if c['surface']==0)!=24 or sum(1 for c in train if c['surface']==1)!=24:
        raise ValueError('v2 train must have 24+24 surfaces')
    return cases,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-comparison',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();cases,manifest=load_v2()
    config={'seed':7,'updates_per_condition':40,'batch_size':4,'learning_rate':.003,'total_wall_seconds':300}
    conditions=[('V2-C1',False,1.0),('V2-C0w',True,0.3)]
    if not args.execute_comparison:
        print(json.dumps({'status':'prepared_not_executed','conditions':[c[0] for c in conditions],
                          'config':config,'max_updates':80,'max_training_exposures':320,'rows':len(cases),
                          'train_rows':48,'dev_rows':24},indent=2));return
    if args.output is None:parser.error('--output required')
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report={'status':'incomplete','execution_opt_in':True,'config':config,'conditions':[],
        'semantic_certified':False,'comparison_claims_eligible':False,
        'change_from_v1':'train 24->48 (both orders); dev texts identical; V2-C0w uses state_weight 0.3',
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'tools/run_single_help_trial.py',ROOT/'tools/analyze_single_help_role_collapse.py',
             ROOT/'state/language_understanding/single_help_trial02/cases.json',
             ROOT/'brain_engine/gradient_updates.py']}}
    def save():
        report['elapsed_seconds']=time.monotonic()-start
        temp=args.output/'result.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');os.replace(temp,args.output/'result.json')
    def guard():
        if time.monotonic()-start>=300:raise TimeoutError('cooperative v2 wall cap')
    model=None;entry=None;save()
    try:
        for cid,include_state,state_weight in conditions:
            guard()
            model=HelpComparisonModel(role_heads='shared',seed=7)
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
                    hp,hc=model.role_forward(c['text'],'helper');rp,rc=model.role_forward(c['text'],'recipient')
                    hi=hc['pairs'].index(tuple(c['helper']));ri=hc['pairs'].index(tuple(c['recipient']))
                    _,hg=model.role_loss_grad(c['text'],'helper',c['helper'])
                    _,rg=model.role_loss_grad(c['text'],'recipient',c['recipient'])
                    rows.append({'case_id':c['case_id'],
                        'branches':[question_sensitivity(model,c['text'],role) for role in ['helper','recipient']],
                        'helper_query_helper_minus_recipient_logp':float(hp[hi]-hp[ri]),
                        'recipient_query_helper_minus_recipient_logp':float(rp[hi]-rp[ri]),
                        'encoder_gradient_cosine':cosine(hg,rg,[k for k in hg if k=='embedding' or k.startswith(('f_','b_'))])})
                return rows
            snapshot('initial');entry['sensitivity_before']=sensitivity();save()
            def progress(result):
                result['condition']=cid
                entry['training']=result;save()
            run_condition(TrainingView(model,include_state,state_weight),cases,'full',config,guard,progress)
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
