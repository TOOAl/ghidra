#!/usr/bin/env python3
"""Opt-in nonresumable phase-0 trial. Default only validates data/config."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.single_help_model import SingleHelpModel
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.h1a_span import utf8_view
CONFIG=ROOT/'evaluation/single_help_trial01.json'


def digest_params(model):
    h=hashlib.sha256()
    for k,v in sorted(model.params.items()):h.update(k.encode());h.update(v.tobytes())
    return h.hexdigest()


def load_trial():
    config=json.loads(CONFIG.read_text());path=ROOT/config['dataset']
    cases=json.loads(path.read_text());manifest=json.loads((path.parent/'manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['cases_sha256']:raise ValueError('dataset hash mismatch')
    if config['conditions']!=['full','frozen_encoder']:raise ValueError('conditions changed')
    if not 0<config['updates_per_condition']<=40 or not 0<config['batch_size']<=4:raise ValueError('update or batch cap exceeded')
    if not 0<config['total_wall_seconds']<=300:raise ValueError('time cap exceeded')
    ids=set();families={};counts={}
    for c in cases:
        if c['case_id'] in ids:raise ValueError('duplicate id')
        ids.add(c['case_id']);utf8_view(c['text'],256)
        if c['clause_state'] not in SingleHelpModel.STATES:raise ValueError('invalid state')
        for role in ['helper','recipient']:
            a,b=c[role]
            if type(a) is not int or type(b) is not int or not 0<=a<b<=len(c['text']):raise ValueError('invalid role span')
        families.setdefault(c['family_id'],set()).add(c['split'])
        counts[c['split']]=counts.get(c['split'],0)+1
    if counts!={'train':24,'observed_development':24} or any(len(v)!=1 for v in families.values()):raise ValueError('split violation')
    return config,cases,manifest


def evaluate(model,cases,guard):
    groups={};predictions=[]
    for c in cases:
        guard();p=model.predict_components(c['text'])
        hits={role:p[role]['span']==c[role] for role in ['helper','recipient']}
        hits['state']=p['clause_state']==c['clause_state'];hits['joint']=all(hits.values())
        hits['false_null']=p['helper']['span'] is None or p['recipient']['span'] is None
        for group in ['all','state:'+c['clause_state'],'surface:'+str(c['surface'])]:
            row=groups.setdefault(group,{'total':0,**{k:0 for k in hits}});row['total']+=1
            for k,v in hits.items():row[k]+=int(v)
        predictions.append({'case_id':c['case_id'],'helper':p['helper']['span'],'recipient':p['recipient']['span'],'state':p['clause_state']})
    return {'counts':groups,'predictions':predictions}


def run_condition(model,cases,condition,config,guard,progress):
    train=[c for c in cases if c['split']=='train'];dev=[c for c in cases if c['split']=='observed_development']
    result={'condition':condition,'initial_parameter_sha256':digest_params(model),'updates_completed':0,
            'training_text_exposures':0,'loss_trace':[],'status':'incomplete'}
    progress(result)
    result['before']={}
    for name,rows in [('train',train),('development',dev)]:
        result['before'][name]=evaluate(model,rows,guard);progress(result)
    optimizer=AdamUpdates(model.params,rate=config['learning_rate'])
    rng=np.random.default_rng(config['seed']+100)
    for _ in range(config['updates_per_condition']):
        guard();grads={k:np.zeros_like(v) for k,v in model.params.items()};losses=[]
        for index in rng.integers(0,len(train),size=config['batch_size']):
            guard();c=train[int(index)]
            loss,g=model.joint_loss_grad(c['text'],c['helper'],c['recipient'],c['clause_state'])
            if not np.isfinite(loss) or not all(np.isfinite(v).all() for v in g.values()):raise FloatingPointError('nonfinite training values')
            result['training_text_exposures']+=1
            losses.append(loss)
            for k in grads:grads[k]+=g[k]/config['batch_size']
        if condition=='frozen_encoder':
            for k in grads:
                if k=='embedding' or k.startswith(('f_','b_')):grads[k].fill(0)
        guard();optimizer.apply(model.params,grads)
        if not all(np.isfinite(v).all() for v in model.params.values()):raise FloatingPointError('nonfinite parameters')
        result['updates_completed']+=1;result['loss_trace'].append(float(np.mean(losses)));progress(result)
    result['after']={}
    for name,rows in [('train',train),('development',dev)]:
        result['after'][name]=evaluate(model,rows,guard);progress(result)
    result['final_parameter_sha256']=digest_params(model);result['status']='complete';progress(result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-exploratory',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();config,cases,manifest=load_trial()
    if not args.execute_exploratory:
        print(json.dumps({'status':'validated_not_executed','rows':len(cases),'updates':0,'config':config},ensure_ascii=False,indent=2));return
    if args.output is None:parser.error('--output required for execution')
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report={'status':'incomplete','config':config,'conditions':[],
        'execution_opt_in':True,'semantic_certified':False,'world_truth_verified':False,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
          [CONFIG,ROOT/config['dataset'],Path(__file__),ROOT/'brain_engine/single_help_model.py',ROOT/'brain_engine/h1a_span.py',ROOT/'brain_engine/gradient_updates.py']}}
    def save():
        report['elapsed_seconds']=time.monotonic()-start
        p=args.output/'result.json';temp=args.output/'result.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');os.replace(temp,p)
    def guard():
        if time.monotonic()-start>=config['total_wall_seconds']:raise TimeoutError('cooperative total time cap reached')
    save()
    try:
        for condition in config['conditions']:
            guard();model=SingleHelpModel(seed=config['seed'])
            report['conditions'].append({})
            def progress(result):report['conditions'][-1]=result;save()
            run_condition(model,cases,condition,config,guard,progress)
        full,frozen=report['conditions']
        if full['initial_parameter_sha256']!=frozen['initial_parameter_sha256']:
            raise ValueError('paired initialization mismatch')
        def joint(row,stage,split):
            counts=row[stage][split]['counts']['all'];return counts['joint']/counts['total']
        train_gain=joint(full,'after','train')-joint(full,'before','train')
        dev_gain=joint(full,'after','development')-joint(full,'before','development')
        report['diagnostic_summary']={'full_train_joint_gain':train_gain,'full_development_joint_gain':dev_gain,
            'final_full_minus_frozen_development_joint':joint(full,'after','development')-joint(frozen,'after','development'),
            'positive_signal_proposal_met':train_gain>=.25 and dev_gain>=.125,
            'meaning':'exploratory descriptive signal only, not independent understanding or adoption'}
        report['status']='complete'
        report['comparison_eligible']=True
    except (TimeoutError,FloatingPointError,KeyboardInterrupt) as exc:
        report['stop_reason']=type(exc).__name__+': '+str(exc);report['comparison_eligible']=False
    finally:save()
    print(json.dumps({'status':report['status'],'result':str(args.output/'result.json')},ensure_ascii=False))
    if report['status']!='complete':raise SystemExit(2)


if __name__=='__main__':main()
