#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.role_pair_objective import validate_pairs,sample_pairs,gradients
from run_role_scaling import diagnose


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Post-failure paired-supervision weight training, not independent reasoning validation')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_pairs01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_pair_learning_protocol.json';protocol=json.loads(pp.read_text())
    corpus_path=ROOT/'state/text_weight_pilot/roles01/corpus.json';corpus=json.loads(corpus_path.read_text())
    validate_pairs(corpus['train'])
    cpdir=ROOT/'state/text_weight_pilot/role_interactions01'
    parents={s:cpdir/f'position_cross_products_{s}_first8_initial.npz' for s in protocol['seeds']}
    parent_hashes={str(s):sha(p) for s,p in parents.items()}
    out.mkdir(parents=True)
    result={'status':'executed_post_failure_paired_supervision_comparison','protocol':protocol,'runs':[],
      'parents':parent_hashes,'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),
      'corpus_sha256':sha(corpus_path),'objective_sha256':sha(ROOT/'brain_engine/role_pair_objective.py'),
      'model_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
      'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),
      'metrics_sha256':sha(ROOT/'tools/run_role_scaling.py'),'numpy_version':np.__version__}}
    s=protocol['training']
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            model=RoleInteractionLearner.load(parents[seed])
            data={k:(model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])) for k,rows in corpus.items()}
            x,y=data['train']
            opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
            weight=s['rank_weight'] if arm=='paired_ce_plus_rank' else 0.
            stages=[]
            for step in range(s['steps']+1):
                if step in protocol['evaluation']['steps']:
                    total,_,parts=gradients(model,x,y,weight)
                    stages.append({'step':step,'training_objective':total,'loss_components':parts,
                      'metrics':{k:diagnose(model,v,[.9]) for k,v in data.items()}})
                if step==s['steps']: break
                ids=model.rng.integers(0,len(y),s['case_batch']) if arm=='independent_ce' else sample_pairs(model.rng,len(y),s['case_batch'])
                _,g,_=gradients(model,x[ids],y[ids],weight);opt.apply(model.params,g);model.updates+=1
            stem=f'{seed}_{arm}';path=out/(stem+'.npz')
            model.save(path);opt.save(out/(stem+'_optimizer.npz'))
            result['runs'].append({'seed':seed,'arm':arm,'updates':model.updates,
                  'stages':stages,'checkpoint':path.name,'sha256':sha(path)})
            final=stages[-1]['metrics']
            print(seed,arm,'train',round(final['train']['accuracy'],4),'audit',round(final['audit']['accuracy'],4),
                  'CE',round(final['audit']['cross_entropy'],5),'both',round(final['audit']['both_claims_correct'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==parent_hashes[str(seed)] for seed,p in parents.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
