#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,hashlib,argparse,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.role_pair_objective import sample_pairs,validate_pairs,gradients
from run_role_scaling import diagnose
from stress_role_pair_learning import transform_rows


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variant(rows,kind):
    if kind=='canonical': return [dict(r) for r in rows]
    if kind=='reverse': return transform_rows(rows,'reverse_record_field_order')
    if kind=='spaced': return transform_rows(rows,'extra_spaces_in_record_and_claim')
    if kind=='reverse_spaced': return variant(variant(rows,'reverse'),'spaced')
    if kind=='compact':
        return [dict(r,premise=r['premise'].replace(' ',''),claim=r['claim'].replace(' ','')) for r in rows]
    raise ValueError('unknown variant')


def new_name_cases(names):
    if len(set(names))!=len(names): raise ValueError('unique names required')
    rows=[]
    for sender,recipient in itertools.permutations(names,2):
        premise=f'발신자: {sender}; 수신자: {recipient}.'
        for role,correct,other in [('발신자',sender,recipient),('수신자',recipient,sender)]:
            for name,label in [(correct,1),(other,0)]:
                rows.append({'record_group':f'{sender}->{recipient}','premise':premise,'claim':f'{role}: {name}.','label':label})
    return rows


def encode(model,rows):
    return model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])


def main():
    parser=argparse.ArgumentParser(description='Authored surface-invariance training, development only')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_invariance01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_invariance_protocol.json';protocol=json.loads(pp.read_text())
    cpdir=ROOT/'state/text_weight_pilot/role_interactions01'
    corpus_path=ROOT/'state/text_weight_pilot/roles01/corpus.json';corpus=json.loads(corpus_path.read_text())
    new_rows=new_name_cases(protocol['new_names'])
    old_names={n for r in corpus['train']+corpus['audit'] for n in r['record_group'].split('->')}
    if old_names.intersection(protocol['new_names']): raise ValueError('new names overlap old names')
    tests={**{'old_audit_'+k:variant(corpus['audit'],k) for k in ['canonical','reverse','spaced','reverse_spaced','compact']},
           **{'new_names_'+k:variant(new_rows,k) for k in ['canonical','reverse','compact']}}
    training={arm:[r for kind in kinds for r in variant(corpus['train'],kind)] for arm,kinds in protocol['train_variants'].items()}
    for rows in training.values(): validate_pairs(rows)
    # No literal record/claim pair from any test set is exposed to training.
    test_pairs={(r['premise'],r['claim']) for rows in tests.values() for r in rows}
    for rows in training.values():
        if test_pairs.intersection((r['premise'],r['claim']) for r in rows): raise ValueError('literal train/test overlap')
    out.mkdir(parents=True)
    (out/'cases.json').write_text(json.dumps({'training':training,'evaluation':tests},ensure_ascii=False,indent=2)+'\n')
    parents={s:cpdir/f'position_cross_products_{s}_first8_initial.npz' for s in protocol['seeds']}
    hashes={str(s):sha(p) for s,p in parents.items()}
    result={'status':'post_failure_development_surface_augmentation','protocol':protocol,'runs':[],'parent_hashes':hashes,
      'counts':{'train':{k:len(v) for k,v in training.items()},'evaluation':{k:len(v) for k,v in tests.items()}},
      'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'source_corpus_sha256':sha(corpus_path),
        'cases_sha256':sha(out/'cases.json'),'model_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
        'objective_sha256':sha(ROOT/'brain_engine/role_pair_objective.py'),'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),
        'metrics_sha256':sha(ROOT/'tools/run_role_scaling.py'),'transforms_sha256':sha(ROOT/'tools/stress_role_pair_learning.py'),
        'numpy_version':np.__version__}}
    s=protocol['training']
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            model=RoleInteractionLearner.load(parents[seed]);x,y=encode(model,training[arm])
            encoded_tests={k:encode(model,rows) for k,rows in tests.items()}
            unknown={k:sum(model.lookup.get(c,0)==0 for r in rows for field in ['premise','claim'] for c in r[field]) for k,rows in tests.items()}
            before={k:diagnose(model,v,[.9]) for k,v in encoded_tests.items()}
            opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
            for _ in range(s['steps']):
                ids=sample_pairs(model.rng,len(y),s['case_batch'])
                _,g,_=gradients(model,x[ids],y[ids],0);opt.apply(model.params,g);model.updates+=1
            stem=f'{seed}_{arm}';path=out/(stem+'.npz');model.save(path);opt.save(out/(stem+'_optimizer.npz'))
            after={k:diagnose(model,v,[.9]) for k,v in encoded_tests.items()}
            result['runs'].append({'seed':seed,'arm':arm,'updates':model.updates,'training_fit':diagnose(model,(x,y),[.9]),
                'before':before,'after':after,'unknown_input_characters':unknown,'checkpoint':path.name,'sha256':sha(path)})
            print(seed,arm,'fit',round(result['runs'][-1]['training_fit']['accuracy'],4),
                  {k:round(v['accuracy'],4) for k,v in after.items()},flush=True)
    result['parents_unchanged']=all(sha(p)==hashes[str(s)] for s,p in parents.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
