#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.role_text_learner import RoleTextLearner
from brain_engine.gradient_updates import AdamUpdates


def collisions(keys,labels):
    if len(keys)!=len(labels) or not len(labels): raise ValueError('nonempty aligned data required')
    groups=defaultdict(Counter)
    for key,y in zip(keys,labels): groups[key][int(y)]+=1
    return {'examples':len(labels),'distinct_representations':len(groups),
            'conflicting_groups':sum(len(v)>1 for v in groups.values()),
            'maximum_deterministic_accuracy':sum(max(v.values()) for v in groups.values())/len(labels)}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Post-failure role learner diagnostics, not independent evaluation')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_diagnostics01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_diagnostic_protocol.json';protocol=json.loads(pp.read_text())
    source=ROOT/'state/text_weight_pilot/roles01';corpus=json.loads((source/'corpus.json').read_text())
    out.mkdir(parents=True)
    result={'status':'post_failure_development_diagnostic','protocol':protocol,'arms':{},
            'source_hashes':{p.name:sha(p) for p in [source/'corpus.json',source/'mean_bag_initial.npz',source/'position_bins_initial.npz']},
            'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),
                          'model_sha256':sha(ROOT/'brain_engine/role_text_learner.py'),
                          'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy_version':np.__version__}}
    for arm in protocol['arms']:
        initial=source/(arm+'_initial.npz');base=RoleTextLearner.load(initial)
        data={k:(base.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])) for k,rows in corpus.items()}
        diagnosis={k:{'literal':collisions([(r['premise'],r['claim']) for r in corpus[k]],v[1]),
                       'encoded':collisions([row.tobytes() for row in v[0]],v[1])} for k,v in data.items()}
        outputs={}
        for scope in ('first8','full'):
            fit=tuple(v[:8] for v in data['train']) if scope=='first8' else data['train']
            for optimizer,config in protocol['optimizers'].items():
                model=RoleTextLearner.load(initial)
                state=AdamUpdates(model.params,**config) if optimizer=='adam' else None
                before=model.measure(*fit)
                for _ in range(protocol['steps']):
                    ids=model.rng.integers(0,len(fit[1]),protocol['batch'])
                    _,grads=model.gradients(fit[0][ids],fit[1][ids])
                    if state: state.apply(model.params,grads)
                    else:
                        for key in model.params: model.params[key]-=config['rate']*grads[key]
                    model.updates+=1
                stem=f'{arm}_{scope}_{optimizer}'
                path=out/(stem+'.npz');model.save(path)
                if state: state.save(out/(stem+'_optimizer.npz'))
                after={k:model.measure(*v) for k,v in data.items()}
                outputs[f'{scope}_{optimizer}']={'checkpoint':path.name,'sha256':sha(path),
                    'fit_examples':len(fit[1]),'before_fit':before,'after_fit':model.measure(*fit),
                    'after':after,'updates':model.updates,'optimizer_state_saved':state is not None}
                print(arm,scope,optimizer,'fit',round(outputs[f'{scope}_{optimizer}']['after_fit']['accuracy'],4),
                      'train',round(after['train']['accuracy'],4),'audit',round(after['audit']['accuracy'],4),flush=True)
        result['arms'][arm]={'collisions':diagnosis,'runs':outputs}
    result['parents_unchanged']=all(sha(source/name)==digest for name,digest in result['source_hashes'].items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
