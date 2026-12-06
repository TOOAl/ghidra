#!/usr/bin/env python3
import copy,json,argparse,hashlib
import numpy as np
from run_record_set_pilot import ROOT,RecordSetLearner,AdamUpdates,encode,score,take,sha
from run_multi_evidence import render
from brain_engine.typed_evidence import evaluate,STATES


def probes(rows):
    result=[]
    for row in rows:
        swapped=copy.deepcopy(row)
        for record in swapped['records']:
            record['event']={'가':'나','나':'가'}[record['event']]
        swapped['claim_fields']['event']={'가':'나','나':'가'}[swapped['claim_fields']['event']]
        swapped['premise']=render(swapped['records'])
        c=swapped['claim_fields'];swapped['claim']=f"기록: {c['event']}; {c['role']}: {c['value']}."
        swapped['condition']='event_swap_'+row['condition'];result.append(swapped)
        if row['condition']=='conflict':
            near=copy.deepcopy(row);a,b=near['records'];role=near['claim_fields']['role']
            # Keep only the claimed role different; do not change target role values.
            for k in a['fields']:
                if k!=role: b['fields'][k]=a['fields'][k]
            near['premise']=render(near['records']);near['condition']='one_role_conflict';result.append(near)
    for row in result:
        if STATES.index(evaluate(row['records'],row['claim_fields'])['state'])!=row['label']:
            raise ValueError('probe target mismatch')
    return result


def hard_pool(model,train,encoded):
    ids=np.array([i for i,r in enumerate(train) if r['label']==3])
    p=model.forward(take(encoded,ids))[2]
    loss=-np.log(np.maximum(p[:,3],1e-300))
    return ids[np.argsort(-loss,kind='stable')[:max(1,len(ids)//4)]]


def sample(rng,new_y,old_y,hard=None):
    ids=[];offset=len(new_y)
    for c in range(3):
        ids.extend(rng.choice(np.flatnonzero(new_y==c),8).tolist())
        ids.extend((offset+rng.choice(np.flatnonzero(old_y==c),8)).tolist())
    conflict=np.flatnonzero(new_y==3)
    ids.extend(rng.choice(conflict,8 if hard is not None else 16).tolist())
    if hard is not None: ids.extend(rng.choice(hard,8).tolist())
    return np.array(ids)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=__import__('pathlib').Path,default=ROOT/'state/text_weight_pilot/record_conflict01');args=parser.parse_args()
    out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_conflict_protocol.json';protocol=json.loads(pp.read_text())
    newp=ROOT/'state/text_weight_pilot/multi_evidence01/cases.json';oldp=ROOT/'state/text_weight_pilot/role_evidence01/cases.json'
    new=json.loads(newp.read_text());old=json.loads(oldp.read_text());probe=probes(new['audit'])
    out.mkdir(parents=True);(out/'probes.json').write_text(json.dumps(probe,ensure_ascii=False,indent=2)+'\n')
    result={'protocol':protocol,'runs':[],'parent_hashes':{},'provenance':{'protocol':sha(pp),'runner':sha(__file__),'new_cases':sha(newp),'old_cases':sha(oldp),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'probes':sha(out/'probes.json'),'numpy':np.__version__}}
    for seed in protocol['seeds']:
        parent=ROOT/f'state/text_weight_pilot/record_set01/{seed}_record_minmax.npz';op=parent.with_name(f'{seed}_record_minmax_optimizer.npz')
        result['parent_hashes'][str(parent)]=sha(parent);result['parent_hashes'][str(op)]=sha(op)
        for arm in protocol['arms']:
            model=RecordSetLearner.load(parent);opt=AdamUpdates.load(op,model.params)
            train=encode(model,new['train']+old['train']);audit=encode(model,new['audit']);legacy=encode(model,old['audit']);probe_x=encode(model,probe)
            hard=hard_pool(model,new['train'],train[0]);ny=train[1][:len(new['train'])];oy=train[1][len(new['train']):]
            before={'multi':score(model,new['audit'],audit),'legacy':model.measure(*legacy),'probes':score(model,probe,probe_x)}
            rng=np.random.default_rng(seed+protocol['schedule_seed_offset']);counts=np.zeros(len(train[1]),dtype=int);digest=hashlib.sha256()
            for _ in range(protocol['steps']):
                ids=sample(rng,ny,oy,hard if arm=='hard_conflict' else None);digest.update(ids.tobytes());np.add.at(counts,ids,1)
                _,g=model.gradients(take(train[0],ids),train[1][ids]);opt.apply(model.params,g);model.updates+=1
            path=out/f'{seed}_{arm}.npz';model.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            after={'multi':score(model,new['audit'],audit),'legacy':model.measure(*legacy),'probes':score(model,probe,probe_x)}
            row={'seed':seed,'arm':arm,'before':before,'after':after,'hard_train_indices':hard.tolist(),'sample_hash':digest.hexdigest(),'exposures_per_index':counts.tolist(),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'old_exposures':int(counts[len(ny):].sum()),'updates':model.updates,'adam_step':opt.step,'checkpoint_sha256':sha(path)}
            result['runs'].append(row)
            print(seed,arm,'multi',after['multi']['accuracy'],'duplicate',after['multi']['per_condition']['duplicate'],'conflict',after['multi']['per_condition']['conflict'],'legacy',after['legacy']['accuracy'],'one_role',after['probes']['per_condition']['one_role_conflict'],flush=True)
    result['parents_unchanged']=all(sha(p)==h for p,h in result['parent_hashes'].items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
