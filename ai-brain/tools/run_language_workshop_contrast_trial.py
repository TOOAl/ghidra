#!/usr/bin/env python3
"""Explicit one-arm authored development trial, never an operational install."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot
from brain_engine.language_workshop_contrastive import RoleContrastView
from run_help_role_token_v5 import load_v2
from run_single_help_trial import run_condition,evaluate
from run_language_forge_state_weight_dev import evaluate_probe


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute-development-only',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.execute_development_only:
        print('prepared_not_executed: one author-development candidate, 80 updates, 320 exposures')
        return
    if args.output is None:parser.error('--output required')
    cases,manifest=load_v2()
    probe_path=ROOT/'evaluation/language_forge_counterfactual_dev_20261108.json'
    probes=json.loads(probe_path.read_text())['cases']
    cfg={'seed':7,'updates_per_condition':80,'batch_size':4,'learning_rate':0.003,
         'total_wall_seconds':120,'contrast_weight':0.25,'state_weight':0.3}
    # An existing output is evidence, never overwrite it.
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    record={'status':'incomplete','purpose':'author_development_only',
            'promotion_eligible':False,'model_installed':False,'config':cfg,
            'cases_sha256':manifest['cases_sha256'],
            'probe_sha256':hashlib.sha256(probe_path.read_bytes()).hexdigest()}
    def save():
        tmp=args.output/'result.tmp'
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        tmp.replace(args.output/'result.json')
    def guard():
        if time.monotonic()-start>cfg['total_wall_seconds']:
            raise TimeoutError('contrast trial wall budget exceeded')
    save()
    try:
        model=HelpRoleTokenFilmModel(seed=cfg['seed'])
        view=RoleContrastView(model,cfg['state_weight'],cfg['contrast_weight'])
        def progress(r):
            record['training']=r
            if r.get('updates_completed',0)%10==0 or r.get('status')=='complete':save()
        run_condition(view,cases,'full',cfg,guard,progress)
        record['probe']=evaluate_probe(model,probes)
        snapshot=args.output/'contrast.npz'
        save_snapshot(snapshot,model,provenance={'purpose':'development_only',
            'updates':80,'cases_sha256':manifest['cases_sha256'],
            'contrast_weight':cfg['contrast_weight']})
        loaded,_=load_snapshot(snapshot)
        dev=[c for c in cases if c['split']=='observed_development']
        if evaluate(loaded,dev,guard)!=record['training']['after']['development'] or \
                evaluate_probe(loaded,probes)!=record['probe']:
            raise ValueError('reloaded model does not reproduce predictions and scores')
        record['snapshot_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
        record['reloaded_replay']=True
        record['status']='complete'
    except Exception as exc:
        record['error']=type(exc).__name__
        raise
    finally:
        record['elapsed_seconds']=time.monotonic()-start
        save()


if __name__=='__main__':main()
