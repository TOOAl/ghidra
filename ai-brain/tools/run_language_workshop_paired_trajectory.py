#!/usr/bin/env python3
"""Opt-in paired 80-update trajectory on authored data; no model installation."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot
from brain_engine.language_workshop_contrastive import RoleContrastView
from run_help_role_token_v5 import load_v2
from run_single_help_trial import run_condition,evaluate,digest_params
from run_language_forge_state_weight_dev import evaluate_probe
from audit_language_workshop_paired_step import losses


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute-development-only',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--observe-checkpoints',action='store_true',
                        help='read-only evaluation at predeclared updates')
    args=parser.parse_args()
    if not args.execute_development_only:
        print('prepared_not_executed: 2 arms x 80 updates, 640 exposures')
        return
    if args.output is None:parser.error('--output required')
    cases,manifest=load_v2()
    probe_path=ROOT/'evaluation/language_forge_counterfactual_dev_20261108.json'
    probes=json.loads(probe_path.read_text())['cases']
    train=[c for c in cases if c['split']=='train']
    dev=[c for c in cases if c['split']=='observed_development']
    indices=np.random.default_rng(107).integers(0,len(train),size=4)
    anchor=[train[int(i)] for i in indices]
    cfg={'seed':7,'updates_per_condition':80,'batch_size':4,'learning_rate':.003,
         'total_wall_seconds':240 if args.observe_checkpoints else 180,
         'state_weight':.3,'contrast_weights':[0.,.25],
         'observe_checkpoints':args.observe_checkpoints}
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    record={'status':'incomplete','purpose':'authored_development_only',
            'model_installed':False,'promotion_eligible':False,'config':cfg,
            'cases_sha256':manifest['cases_sha256'],
            'probe_sha256':hashlib.sha256(probe_path.read_bytes()).hexdigest(),
            'anchor_ids':[c['case_id'] for c in anchor], 'arms':[]}
    def save():
        tmp=args.output/'result.tmp'
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        tmp.replace(args.output/'result.json')
    def guard():
        if time.monotonic()-start>=cfg['total_wall_seconds']:
            raise TimeoutError('paired trajectory budget exceeded')
    save()
    try:
        for weight in cfg['contrast_weights']:
            guard()
            model=HelpRoleTokenFilmModel(seed=7)
            arm={'contrast_weight':weight,'initial_sha256':digest_params(model),
                 'anchor_losses':[],'checkpoints':[],'status':'incomplete'}
            record['arms'].append(arm);save()
            seen=set()
            def progress(value):
                step=value.get('updates_completed',0)
                if step in (0,1,10,20,30,40,50,60,70,80) and step not in seen:
                    arm['anchor_losses'].append({'step':step,**losses(model,anchor)})
                    if args.observe_checkpoints:
                        guard()
                        arm['checkpoints'].append({'step':step,
                            'development':evaluate(model,dev,guard),
                            'probe':evaluate_probe(model,probes)})
                    seen.add(step)
                if step%10==0 or value.get('status')=='complete':
                    arm['training']=value;save()
            run_condition(RoleContrastView(model,.3,weight),cases,'full',cfg,guard,progress)
            arm['probe']=evaluate_probe(model,probes)
            snapshot=args.output/('baseline.npz' if weight==0 else 'contrast.npz')
            save_snapshot(snapshot,model,provenance={'purpose':'development_only',
                'contrast_weight':weight,'updates':80,'cases_sha256':manifest['cases_sha256']})
            loaded,_=load_snapshot(snapshot)
            if (evaluate(loaded,dev,guard)!=arm['training']['after']['development'] or
                    evaluate_probe(loaded,probes)!=arm['probe']):
                raise ValueError('saved model prediction replay mismatch')
            arm['snapshot_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
            arm['reloaded_replay']=True
            arm['status']='complete';save()
        if record['arms'][0]['initial_sha256']!=record['arms'][1]['initial_sha256']:
            raise AssertionError('initialization differs')
        record['status']='complete'
    except Exception as exc:
        record['error']=type(exc).__name__
        raise
    finally:
        record['elapsed_seconds']=time.monotonic()-start
        save()


if __name__=='__main__':main()
