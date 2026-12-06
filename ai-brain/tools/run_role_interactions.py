#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_text_learner import RoleTextLearner
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.gradient_updates import AdamUpdates


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Post-failure generic text interaction development comparison')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_interactions01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_interaction_protocol.json';protocol=json.loads(pp.read_text())
    source=ROOT/'state/text_weight_pilot/roles01';cp=source/'position_bins_initial.npz'
    base_saved=RoleTextLearner.load(cp);corpus=json.loads((source/'corpus.json').read_text())
    out.mkdir(parents=True)
    result={'status':'post_failure_development_interaction_comparison','protocol':protocol,'runs':[],
            'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'corpus_sha256':sha(source/'corpus.json'),
                          'base_checkpoint_sha256':sha(cp),'module_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
                          'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy_version':np.__version__}}
    schedule=protocol['training']
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            bins=1 if arm=='bag_cross_products' else 8
            base=RoleTextLearner.load(cp) if seed==7 and bins==8 else RoleTextLearner(base_saved.vocabulary,bins=bins,seed=seed)
            base.params['embedding']=base_saved.params['embedding'].copy()
            for scope in protocol['scopes']:
                model=RoleInteractionLearner(base.vocabulary,bins=bins,seed=seed,
                                             interaction=arm!='position_zero_interactions',base=base)
                data={k:(model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])) for k,rows in corpus.items()}
                fit=tuple(v[:8] for v in data['train']) if scope=='first8' else data['train']
                stem=f'{arm}_{seed}_{scope}'
                model.save(out/(stem+'_initial.npz'))
                opt=AdamUpdates(model.params,**{k:v for k,v in schedule.items() if k in ['rate','beta1','beta2','epsilon']})
                before={k:model.measure(*v) for k,v in data.items()}
                for _ in range(schedule['steps']):
                    ids=model.rng.integers(0,len(fit[1]),schedule['batch'])
                    _,grad=model.gradients(fit[0][ids],fit[1][ids]);opt.apply(model.params,grad);model.updates+=1
                path=out/(stem+'.npz');model.save(path);opt.save(out/(stem+'_optimizer.npz'))
                after={k:model.measure(*v) for k,v in data.items()}
                result['runs'].append({'seed':seed,'arm':arm,'scope':scope,'fit_count':len(fit[1]),
                    'allocated_parameters':sum(v.size for v in model.params.values()),'before':before,'after':after,
                    'after_fit':model.measure(*fit),'checkpoint':path.name,'sha256':sha(path),
                    'updates':model.updates})
                print(seed,arm,scope,'fit',round(result['runs'][-1]['after_fit']['accuracy'],4),
                      'audit',round(after['audit']['accuracy'],4),flush=True)
    result['parent_unchanged']=sha(cp)==result['provenance']['base_checkpoint_sha256']
    if not result['parent_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
