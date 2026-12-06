#!/usr/bin/env python3
"""Opt-in same-update developmental comparison; NOT promotion/independent test."""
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
from brain_engine.language_forge_policy import review_development_axes
from run_help_role_token_v5 import FilmTrainingView, load_v2
from run_single_help_trial import run_condition,evaluate as evaluate_development


class StopStateEncoderView(FilmTrainingView):
    """Training intervention: role gradients reach encoder, state gradients don't."""
    def joint_loss_grad(self,text,helper,recipient,state):
        hl,hg=self.model.loss_grad(text,self.model.helper_question,helper)
        rl,rg=self.model.loss_grad(text,self.model.recipient_question,recipient)
        sl,sg=self.model.state_loss_grad(text,state)
        grads={}
        for key in self.model.params:
            state_term=0 if key=='embedding' or key.startswith(('f_','b_')) else sg[key]
            grads[key]=.5*(hg[key]+rg[key])+self.state_weight*state_term
        return .5*(hl+rl)+self.state_weight*sl,grads


def project_conflicting_state(role, state, keys):
    """Project state gradient off role direction only when their dot is negative.

    Same shared parameter inventory; no normalization across nonshared heads.
    Zero-role gradient cannot define a direction, so leave state unchanged.
    """
    dot=sum(float(np.sum(role[k]*state[k])) for k in keys)
    norm2=sum(float(np.sum(role[k]*role[k])) for k in keys)
    ratio=dot/norm2 if dot<0 and norm2>0 else 0.0
    return {k:state[k]-ratio*role[k] for k in keys}


class ProjectConflictingStateView(FilmTrainingView):
    """Development hypothesis: avoid state updates opposing role on shared encoder."""
    def joint_loss_grad(self,text,helper,recipient,state):
        hl,hg=self.model.loss_grad(text,self.model.helper_question,helper)
        rl,rg=self.model.loss_grad(text,self.model.recipient_question,recipient)
        sl,sg=self.model.state_loss_grad(text,state)
        keys=[k for k in self.model.params if k=='embedding' or k.startswith(('f_','b_'))]
        role={k:.5*(hg[k]+rg[k]) for k in keys}
        adjusted=project_conflicting_state(role,sg,keys)
        grads={k:.5*(hg[k]+rg[k])+self.state_weight*(adjusted[k] if k in adjusted else sg[k])
               for k in self.model.params}
        return .5*(hl+rl)+self.state_weight*sl,grads


def evaluate_probe(model, cases):
    results=[]
    for c in cases:
        p=model.predict_components(c['text'])
        results.append({'id':c['id'],'helper':p['helper']['quote'],
                        'recipient':p['recipient']['quote'],'state':p['clause_state'],
                        'role_pair_exact':p['helper']['quote']==c['helper'] and p['recipient']['quote']==c['recipient'],
                        'state_exact':p['clause_state']==c['state']})
    return {'total':len(results),'role_pair_exact':sum(r['role_pair_exact'] for r in results),
            'state_exact':sum(r['state_exact'] for r in results),
            'joint_exact':sum(r['role_pair_exact'] and r['state_exact'] for r in results),
            'predictions':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-development-only',action='store_true')
    parser.add_argument('--include-projected',action='store_true',help='test gradient-conflict hypothesis in fourth arm')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.execute_development_only:
        print('Prepared only: same 80 updates/320 exposures, state weights 0.3 and 1.0; no training.');return
    if args.output is None: parser.error('--output required')
    cases,manifest=load_v2()
    probe_path=ROOT/'evaluation/language_forge_counterfactual_dev_20261108.json'
    probe=json.loads(probe_path.read_text())['cases']
    config={'seed':7,'updates_per_condition':80,'batch_size':4,'learning_rate':.003,'total_wall_seconds':300}
    if args.output.exists():raise SystemExit('Output exists; refuse overwrite')
    args.output.mkdir(parents=True)
    start=time.monotonic()
    record={'status':'incomplete','promotion_eligible':False,'independent_evaluation_proven':False,
            'cases_sha256':manifest['cases_sha256'],
            'probe_sha256':hashlib.sha256(probe_path.read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'config':config,'conditions':[]}
    def save():
        tmp=args.output/'result.tmp'
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        os.replace(tmp,args.output/'result.json')
    save()
    try:
        arms=[(0.3,False,False),(1.0,False,False),(1.0,True,False)]
        if args.include_projected:arms.append((1.0,False,True))
        for weight,stop_state_encoder,project_conflict in arms:
            if time.monotonic()-start>=config['total_wall_seconds']:raise TimeoutError('wall cap')
            model=HelpRoleTokenFilmModel(seed=7)
            entry={'state_weight':weight,'stop_state_encoder':stop_state_encoder,
                   'project_conflict':project_conflict,'status':'incomplete'}
            record['conditions'].append(entry);save()
            def guard():
                if time.monotonic()-start>=config['total_wall_seconds']:raise TimeoutError('wall cap')
            def progress(value):
                entry['training']=value
                # Durable UI progress in ten-update chunks; atomic save() keeps
                # readers from seeing half-written JSON after interruption.
                if value.get('updates_completed',0)%10==0 or value.get('status')=='complete':
                    save()
            view=(StopStateEncoderView if stop_state_encoder else
                  ProjectConflictingStateView if project_conflict else FilmTrainingView)(model,True,weight)
            run_condition(view,cases,'full',config,guard,progress)
            entry['probe']=evaluate_probe(model,probe)
            snapshot=args.output/('weight_'+str(weight).replace('.','_')+
                                   ('_stop_state_encoder' if stop_state_encoder else '')+
                                   ('_projected' if project_conflict else '')+'.npz')
            save_snapshot(snapshot,model,provenance={'purpose':'development_only',
                'state_weight':weight,'stop_state_encoder':stop_state_encoder,
                'project_conflict':project_conflict,
                'updates':entry['training']['updates_completed'],
                'cases_sha256':manifest['cases_sha256']})
            entry['snapshot']={'filename':snapshot.name,
                               'sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()}
            loaded,_=load_snapshot(snapshot)
            replay=evaluate_probe(loaded,probe)
            if replay['predictions']!=entry['probe']['predictions']:
                raise ValueError('saved snapshot does not replay probe predictions')
            dev_rows=[c for c in cases if c['split']=='observed_development']
            replay_dev=evaluate_development(loaded,dev_rows,guard)
            if replay_dev!=entry['training']['after']['development']:
                raise ValueError('saved snapshot does not replay development metrics and predictions')
            entry['snapshot']['probe_predictions_replayed']=True
            entry['snapshot']['development_metrics_replayed']=True
            entry['status']='complete'
            save()
        dev={c['case_id']:c for c in cases if c['split']=='observed_development'}
        def axes(entry):
            section=entry['training']['after']['development']
            pair=sum(p['helper']==dev[p['case_id']]['helper'] and
                     p['recipient']==dev[p['case_id']]['recipient']
                     for p in section['predictions'])
            counts=section['counts']['all']
            return {'total':counts['total'],'role_pair':pair,'state':counts['state'],
                    'joint':counts['joint'],'null_role':counts['false_null']}
        baseline=axes(record['conditions'][0])
        record['baseline_axes']=baseline
        record['candidate_reviews']=[{'state_weight':entry['state_weight'],
            'stop_state_encoder':entry['stop_state_encoder'],
            'project_conflict':entry['project_conflict'],'axes':axes(entry),
            'policy':review_development_axes(baseline,axes(entry),same_cases=True,
                independently_reviewed=False,unexposed=False,rights_verified=False)}
            for entry in record['conditions'][1:]]
        record['status']='complete'
    except (TimeoutError,KeyboardInterrupt) as exc:
        record['stop_reason']=str(exc)
    finally:
        record['elapsed_seconds']=time.monotonic()-start
        save()
    print(json.dumps({'status':record['status'],'output':str(args.output/'result.json'),
                      'summary':[{'state_weight':r['state_weight'],'probe':{
                          k:v for k,v in r.get('probe',{}).items() if k!='predictions'},
                          'stop_state_encoder':r['stop_state_encoder'],
                          'project_conflict':r['project_conflict'],
                          'updates':r.get('training',{}).get('updates_completed')}
                          for r in record['conditions']]},ensure_ascii=False,indent=2))
    if record['status']!='complete':raise SystemExit(2)


if __name__=='__main__':main()
