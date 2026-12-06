#!/usr/bin/env python3
import copy,json,argparse,hashlib
from pathlib import Path
import numpy as np
from run_record_single_focus import ROOT,RecordSetLearner,AdamUpdates,encode,take,sha,breakdown,single_confusion


def convert(model):
    if getattr(model,'pooling','minmax')!='minmax': raise ValueError('minmax source required')
    result=copy.deepcopy(model);lo,hi=np.split(model.params['out'],2,axis=0)
    result.params['out']=np.concatenate([lo+hi,hi-lo],axis=0);result.pooling='center_spread'
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_center_spread01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_center_spread_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';cases=json.loads(cp.read_text())
    result={'protocol':protocol,'runs':[],'parents':{},'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    for seed in protocol['seeds']:
        parent=ROOT/f'state/text_weight_pilot/record_resolution01/{seed}_16.npz';result['parents'][str(parent)]=sha(parent)
        base=RecordSetLearner.load(parent)
        for arm in protocol['arms']:
            m=RecordSetLearner.load(parent) if arm=='minmax' else convert(base)
            train=encode(m,cases['train']);dev=encode(m,cases['development'])
            initial_max_probability_difference=max(float(np.max(np.abs(m.forward(data[0])[2]-base.forward(data[0])[2]))) for data in [train,dev])
            if initial_max_probability_difference>1e-12: raise RuntimeError('initial predictions changed')
            def measure():
                t=m.measure(*train);d=m.measure(*dev)
                return {'train':t,'development':d,'single_development':single_confusion(cases['development'],d),'breakdown':breakdown(cases['development'],d)}
            before=measure();m.save(out/f'{seed}_{arm}_initial.npz');opt=AdamUpdates(m.params,rate=0.001);rng=np.random.default_rng(seed+protocol['seed_offset']);counts=np.zeros(len(train[1]),dtype=int);digest=hashlib.sha256();pools=[np.flatnonzero(train[1]==c) for c in range(4)]
            for _ in range(protocol['steps']):
                ids=np.concatenate([rng.choice(p,16) for p in pools]);digest.update(ids.tobytes());np.add.at(counts,ids,1)
                _,g=m.gradients(take(train[0],ids),train[1][ids]);opt.apply(m.params,g);m.updates+=1
            path=out/f'{seed}_{arm}.npz';m.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz');after=measure()
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'initial_max_probability_difference':initial_max_probability_difference,'parameters':sum(v.size for v in m.params.values()),'schedule_sha256':digest.hexdigest(),'exposures_per_train_row':counts.tolist(),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'updates':m.updates,'adam_step':opt.step,'checkpoint_sha256':sha(path)})
            print(seed,arm,'dev',round(after['development']['accuracy'],4),'single',round(after['single_development']['accuracy'],4),'false_conflict',round(after['single_development']['false_conflict_fraction'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==h for p,h in result['parents'].items());assert result['parents_unchanged']
    for seed in protocol['seeds']: assert len({r['schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
