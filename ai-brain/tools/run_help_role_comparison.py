#!/usr/bin/env python3
"""Opt-in four-condition diagnostic. No updates unless --execute-comparison is set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_comparison_model import make_comparison_condition,question_sensitivity
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot
from run_single_help_trial import load_trial,run_condition
from analyze_single_help_role_collapse import cosine


class TrainingView:
    """Keep inference model identity/config separate from objective selection."""
    def __init__(self,model,include_state):self.model=model;self.params=model.params;self.include_state=include_state
    def predict_components(self,text):return self.model.predict_components(text)
    def joint_loss_grad(self,*args):return self.model.comparison_loss_grad(*args,include_state=self.include_state)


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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-comparison',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();old,cases,manifest=load_trial()
    config={'seed':7,'updates_per_condition':40,'batch_size':4,'learning_rate':.003,'total_wall_seconds':600}
    if not args.execute_comparison:
        print(json.dumps({'status':'prepared_not_executed','conditions':['C0','C1','C2','C3'],
                          'config':config,'max_updates':160,'max_training_exposures':640,'rows':len(cases)},indent=2));return
    if args.output is None:parser.error('--output required')
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report={'status':'incomplete','execution_opt_in':True,'config':config,'conditions':[],
        'semantic_certified':False,'comparison_claims_eligible':False,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'tools/run_single_help_trial.py',ROOT/'tools/analyze_single_help_role_collapse.py',ROOT/old['dataset'],
             ROOT/'evaluation/single_help_role_isolation_proposal.json',
             ROOT/'brain_engine/gradient_updates.py']}}
    def save():
        report['elapsed_seconds']=time.monotonic()-start
        temp=args.output/'result.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');os.replace(temp,args.output/'result.json')
    def guard():
        if time.monotonic()-start>=600:raise TimeoutError('cooperative comparison wall cap')
    model=None;entry=None;save()
    try:
        for condition in ['C0','C1','C2','C3']:
            guard();model,include_state=make_comparison_condition(condition,seed=7)
            entry={'id':condition,'state_supervised':include_state,'parameter_count':sum(v.size for v in model.params.values()),'training':{},'snapshots':{}}
            report['conditions'].append(entry)
            def snapshot(tag):
                path=args.output/(condition+'_'+tag+'.npz')
                save_snapshot(path,model,provenance={'condition':condition,'stage':tag,'include_state_loss':include_state,
                    'updates':entry['training'].get('updates_completed',0),'dataset_sha256':manifest['cases_sha256']})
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
                        'routed_role_head_gradient_cosine':cosine(hg,rg,[k for k in hg if k.startswith(('head_','null_','recipient__'))]),
                        'encoder_gradient_cosine':cosine(hg,rg,[k for k in hg if k=='embedding' or k.startswith(('f_','b_'))])})
                return rows
            snapshot('initial');entry['sensitivity_before']=sensitivity();save()
            def progress(result):
                result['condition']=condition
                entry['training']=result;save()
            run_condition(TrainingView(model,include_state),cases,'full',config,guard,progress)
            snapshot('final');entry['sensitivity_after']=sensitivity()
            entry['role_pair_metrics']={stage:{split:role_pair_metrics(entry['training'][stage][split],cases)
                for split in ['train','development']} for stage in ['before','after']};save()
        historical=ROOT/'state/language_understanding/single_help_trial_run01/result.json'
        h=json.loads(historical.read_text())['conditions'][0]
        current=report['conditions'][0]['training']
        report['C0_matches_historical_predictions']=all(current[stage][split]['predictions']==h[stage][split]['predictions']
            for stage in ['before','after'] for split in ['train','development'])
        report['status']='complete'
        report['comparison_claims_eligible']=report['C0_matches_historical_predictions']
    except (TimeoutError,FloatingPointError,KeyboardInterrupt) as exc:
        report['stop_reason']=type(exc).__name__+': '+str(exc)
        if model is not None and entry is not None and entry['training'].get('updates_completed',0)>0 and 'final' not in entry['snapshots']:
            snapshot('partial')
    finally:save()
    print(json.dumps({'status':report['status'],'output':str(args.output/'result.json')}))
    if report['status']!='complete':raise SystemExit(2)


if __name__=='__main__':main()
