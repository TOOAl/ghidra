#!/usr/bin/env python3
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from run_record_pair_split import ROOT,RecordSetLearner,AdamUpdates,encode,take,sha,breakdown

SINGLE={'single','event_single'}


def single_confusion(rows,measurement):
    cm=np.zeros((4,4),dtype=int)
    for r,p in zip(rows,measurement['predictions']):
        if r['condition'] in SINGLE: cm[r['label'],p]+=1
    n=int(cm.sum())
    return {'states':['supported','contradicted','unknown','conflict'],'count':n,'confusion':cm.tolist(),
            'accuracy':float(np.trace(cm)/n) if n else None,'false_conflict_fraction':float(cm[:,3].sum()/n) if n else None}


def sample(rng,y,conditions,focus):
    ids=[];singleton=np.isin(conditions,list(SINGLE))
    for c in range(4):
        if focus and c<2:
            for mask in [singleton,~singleton]:
                pool=np.flatnonzero((y==c)&mask)
                if not len(pool): raise ValueError('missing focus stratum')
                ids.extend(rng.choice(pool,8).tolist())
        else: ids.extend(rng.choice(np.flatnonzero(y==c),16).tolist())
    return np.array(ids)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_single_focus01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_single_focus_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';cases=json.loads(cp.read_text());rp=ROOT/'state/text_weight_pilot/record_resolution01/results.json';prior=json.loads(rp.read_text());source=rp.parent
    result={'protocol':protocol,'runs':[],'parents':{},'saved_prediction_diagnostic':[{'seed':v['seed'],'bins':v['bins'],'single':single_confusion(cases['development'],v['after']['development'])} for v in prior['runs']],
      'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'prior_results':sha(rp),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    conditions=np.array([r['condition'] for r in cases['train']])
    for seed in protocol['seeds']:
        parent=source/f'{seed}_16.npz';op=source/f'{seed}_16_optimizer.npz'
        for p in [parent,op]: result['parents'][str(p)]=sha(p)
        for arm in protocol['arms']:
            m=RecordSetLearner.load(parent);opt=AdamUpdates.load(op,m.params);train=encode(m,cases['train']);dev=encode(m,cases['development'])
            def measure():
                d=m.measure(*dev);t=m.measure(*train)
                return {'train':t,'development':d,'single_development':single_confusion(cases['development'],d),'single_train':single_confusion(cases['train'],t),'breakdown':breakdown(cases['development'],d)}
            before=measure();rng=np.random.default_rng(seed+protocol['seed_offset']);counts=np.zeros(len(train[1]),dtype=int);digest=hashlib.sha256()
            for _ in range(protocol['steps']):
                ids=sample(rng,train[1],conditions,arm=='single_focus');digest.update(ids.tobytes());np.add.at(counts,ids,1)
                _,g=m.gradients(take(train[0],ids),train[1][ids]);opt.apply(m.params,g);m.updates+=1
            path=out/f'{seed}_{arm}.npz';m.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz');after=measure()
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'schedule_sha256':digest.hexdigest(),'exposures_per_train_row':counts.tolist(),'single_exposures':int(counts[np.isin(conditions,list(SINGLE))].sum()),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'updates':m.updates,'adam_step':opt.step,'checkpoint_sha256':sha(path)})
            print(seed,arm,'dev',round(after['development']['accuracy'],4),'single',round(after['single_development']['accuracy'],4),'false_conflict',round(after['single_development']['false_conflict_fraction'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==h for p,h in result['parents'].items());assert result['parents_unchanged']
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
