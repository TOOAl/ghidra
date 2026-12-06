#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.multi_evidence_learner import MultiEvidenceLearner
from brain_engine.record_set_learner import RecordSetLearner
from brain_engine.gradient_updates import AdamUpdates
from run_multi_evidence import encode,score


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def take(x,ids): return tuple(v[ids] for v in x) if isinstance(x,tuple) else x[ids]


def sample_schedule(rng,new_labels,old_labels):
    ids=[];offset=len(new_labels)
    for label in range(4):
        ids.extend(rng.choice(np.flatnonzero(new_labels==label),8 if label<3 else 16).tolist())
        if label<3: ids.extend((offset+rng.choice(np.flatnonzero(old_labels==label),8)).tolist())
    return np.array(ids)


def main():
    parser=argparse.ArgumentParser(description='Shared per-record minmax encoder versus flat character model, development comparison')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_set01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/record_set_protocol.json';protocol=json.loads(pp.read_text())
    parent_dir=ROOT/'state/text_weight_pilot/multi_evidence01'
    new_path=parent_dir/'cases.json';old_path=ROOT/'state/text_weight_pilot/role_evidence01/cases.json'
    new=json.loads(new_path.read_text());old=json.loads(old_path.read_text())
    combined=new['train']+old['train'];new_y=np.array([r['label'] for r in new['train']]);old_y=np.array([r['label'] for r in old['train']])
    parents={s:parent_dir/f'{s}_trained.npz' for s in protocol['seeds']};hashes={str(s):sha(p) for s,p in parents.items()}
    out.mkdir(parents=True)
    result={'status':'executed_record_boundary_architecture_comparison','protocol':protocol,'runs':[],'parent_hashes':hashes,
      'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'new_cases_sha256':sha(new_path),
       'old_cases_sha256':sha(old_path),'record_model_sha256':sha(ROOT/'brain_engine/record_set_learner.py'),
       'flat_model_sha256':sha(ROOT/'brain_engine/multi_evidence_learner.py'),
       'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'metrics_sha256':sha(ROOT/'tools/run_multi_evidence.py'),
       'numpy_version':np.__version__}}
    s=protocol['training']
    for seed in protocol['seeds']:
        parent=MultiEvidenceLearner.load(parents[seed]);parent_legacy=parent.measure(*encode(parent,old['audit']))
        for arm in protocol['arms']:
            model=MultiEvidenceLearner.load(parents[seed]) if arm=='flat_character_bins' else RecordSetLearner(parent)
            model.updates=0
            train_x,train_y=encode(model,combined);test=encode(model,new['audit']);legacy=encode(model,old['audit'])
            before={'multi':score(model,new['audit'],test),'legacy':model.measure(*legacy)}
            single=[r for r in new['audit'] if r['condition']=='single']
            singleton_equal=bool(np.allclose(model.forward(encode(model,single)[0])[2],parent.forward(encode(parent,single)[0])[2],rtol=1e-12,atol=1e-12))
            model.save(out/f'{seed}_{arm}_initial.npz')
            opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
            schedule_rng=np.random.default_rng(seed+s['sampling_seed_offset']);schedule_hash=hashlib.sha256()
            for _ in range(s['steps']):
                ids=sample_schedule(schedule_rng,new_y,old_y);schedule_hash.update(ids.tobytes())
                _,g=model.gradients(take(train_x,ids),train_y[ids]);opt.apply(model.params,g);model.updates+=1
            path=out/f'{seed}_{arm}.npz';model.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            after={'multi':score(model,new['audit'],test),'legacy':model.measure(*legacy)}
            row={'seed':seed,'arm':arm,'before':before,'after':after,'parent_legacy':parent_legacy,
              'singleton_initial_matches_parent':singleton_equal,'sample_schedule_sha256':schedule_hash.hexdigest(),
              'parameters':sum(v.size for v in model.params.values()),'checkpoint':path.name,'sha256':sha(path),
              'added_updates':model.updates}
            result['runs'].append(row)
            a=after['multi'];print(seed,arm,'multi',round(a['accuracy'],4),'duplicate',round(a['per_condition']['duplicate'],4),
              'conflict',round(a['per_condition']['conflict'],4),'legacy',round(after['legacy']['accuracy'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==hashes[str(s)] for s,p in parents.items())
    for seed in protocol['seeds']:
        if len({r['sample_schedule_sha256'] for r in result['runs'] if r['seed']==seed})!=1:
            raise RuntimeError('unmatched batch schedule')
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
