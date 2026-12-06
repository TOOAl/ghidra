#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,argparse
from pathlib import Path
import numpy as np
from run_multi_evidence import ROOT,sha,MultiEvidenceLearner,AdamUpdates,encode,score


def sample_new(rng,labels,conditions,label,count,focus):
    available=np.flatnonzero(labels==label)
    if not len(available): raise ValueError('class missing')
    if focus and label in (0,1):
        if count%2: raise ValueError('focus count must be even')
        dup=np.flatnonzero((labels==label)&(conditions=='duplicate'))
        other=np.flatnonzero((labels==label)&(conditions!='duplicate'))
        if not len(dup) or not len(other): raise ValueError('both duplicate and nonduplicate required')
        return np.concatenate([rng.choice(dup,count//2),rng.choice(other,count//2)])
    return rng.choice(available,count)


def batch(model,new,old,conditions,focus,replay):
    chunks=[];targets=[];sources=[];indices=[]
    for label in range(4):
        new_count=8 if replay and label<3 else 16
        ids=sample_new(model.rng,new[1],conditions,label,new_count,focus)
        chunks.append(new[0][ids]);targets.append(new[1][ids]);indices.extend(ids.tolist());sources.extend(['new']*len(ids))
        if replay and label<3:
            old_ids=model.rng.choice(np.flatnonzero(old[1]==label),8)
            chunks.append(old[0][old_ids]);targets.append(old[1][old_ids]);sources.extend(['old']*8)
    return np.concatenate(chunks),np.concatenate(targets),sources,indices


def diagnostic(model,rows,data):
    result=score(model,rows,data);y=data[1];p=np.array(result['predictions'])
    dup=np.array([r['condition']=='duplicate' for r in rows])
    result['duplicate_false_conflict_fraction']=float((p[dup]==3).mean())
    result['unknown_wrongly_supported_fraction']=float((p[y==2]==0).mean())
    result['known_wrongly_unknown_fraction']=float((p[y<2]==2).mean())
    return result


def main():
    parser=argparse.ArgumentParser(description='Factorial duplicate-focus/replay continuation, development only')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/multi_tuning01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/multi_evidence_tuning_protocol.json';protocol=json.loads(pp.read_text())
    parent_dir=ROOT/'state/text_weight_pilot/multi_evidence01';new_path=parent_dir/'cases.json'
    old_path=ROOT/'state/text_weight_pilot/role_evidence01/cases.json'
    new=json.loads(new_path.read_text());old=json.loads(old_path.read_text());conditions=np.array([r['condition'] for r in new['train']])
    parent_hashes={p.name:sha(p) for seed in protocol['seeds'] for p in [parent_dir/f'{seed}_trained.npz',parent_dir/f'{seed}_optimizer.npz']}
    out.mkdir(parents=True)
    result={'status':'executed_factorial_multi_evidence_continuation','protocol':protocol,'runs':[],'parent_hashes':parent_hashes,
       'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'new_cases_sha256':sha(new_path),'old_cases_sha256':sha(old_path),
                    'model_sha256':sha(ROOT/'brain_engine/multi_evidence_learner.py'),
                    'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),
                    'metrics_sha256':sha(ROOT/'tools/run_multi_evidence.py'),'numpy_version':np.__version__}}
    for seed in protocol['seeds']:
        for arm,config in protocol['arms'].items():
            model=MultiEvidenceLearner.load(parent_dir/f'{seed}_trained.npz')
            opt=AdamUpdates.load(parent_dir/f'{seed}_optimizer.npz',model.params)
            new_train=encode(model,new['train']);old_train=encode(model,old['train'])
            new_test=encode(model,new['audit']);old_test=encode(model,old['audit'])
            before={'multi':diagnostic(model,new['audit'],new_test),'legacy':model.measure(*old_test)}
            exposures={'new':0,'old':0,'duplicate_new':0,'class':[0,0,0,0]}
            for _ in range(protocol['training']['additional_steps']):
                x,y,source,ids=batch(model,new_train,old_train,conditions,config['focus_duplicates'],config['replay'])
                for key in ['old','new']: exposures[key]+=source.count(key)
                exposures['duplicate_new']+=int((conditions[ids]=='duplicate').sum())
                for label in range(4): exposures['class'][label]+=int((y==label).sum())
                _,grad=model.gradients(x,y);opt.apply(model.params,grad);model.updates+=1
            stem=f'{seed}_{arm}';path=out/(stem+'.npz');model.save(path);opt.save(out/(stem+'_optimizer.npz'))
            after={'multi':diagnostic(model,new['audit'],new_test),'legacy':model.measure(*old_test)}
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'sampled_targets':exposures,
               'updates':model.updates,'optimizer_steps':opt.step,'checkpoint':path.name,'sha256':sha(path)})
            a=after['multi'];print(seed,arm,'multi',round(a['accuracy'],4),'duplicate',round(a['per_condition']['duplicate'],4),
                   'false_conflict',round(a['duplicate_false_conflict_fraction'],4),'conflict',round(a['per_condition']['conflict'],4),
                   'legacy',round(after['legacy']['accuracy'],4),flush=True)
    result['parents_unchanged']=all(sha(parent_dir/name)==digest for name,digest in parent_hashes.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
