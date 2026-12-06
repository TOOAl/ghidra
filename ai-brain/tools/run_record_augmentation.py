#!/usr/bin/env python3
import copy,json,argparse,hashlib
from pathlib import Path
import numpy as np
from run_record_conflict import ROOT,RecordSetLearner,AdamUpdates,encode,score,take,sha,probes,sample
from run_multi_evidence import render
from brain_engine.typed_evidence import evaluate,STATES


def transform(row,event=False,near=False):
    r=copy.deepcopy(row)
    if near:
        if r['label']!=3 or len(r['records'])!=2: raise ValueError('two-record conflict required')
        a,b=r['records'];role=r['claim_fields']['role']
        for k in a['fields']:
            if k!=role: b['fields'][k]=a['fields'][k]
    if event:
        for record in r['records']: record['event']={'가':'나','나':'가'}[record['event']]
        r['claim_fields']['event']={'가':'나','나':'가'}[r['claim_fields']['event']]
    r['premise']=render(r['records']);c=r['claim_fields']
    r['claim']=f"기록: {c['event']}; {c['role']}: {c['value']}."
    if STATES.index(evaluate(r['records'],c)['state'])!=r['label']: raise ValueError('changed target')
    return r


def variant_indices(ids,new_count,labels,coins,event,near,total):
    # Four full tables: original, event, near, combined. Old rows never transformed.
    valid=ids<new_count
    e=valid&coins[:,0]&event
    n=valid&(labels[ids]==3)&coins[:,1]&near
    return ids+(e.astype(int)+2*n.astype(int))*total


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_augmentation01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_augmentation_protocol.json';protocol=json.loads(pp.read_text())
    npth=ROOT/'state/text_weight_pilot/multi_evidence01/cases.json';opth=ROOT/'state/text_weight_pilot/role_evidence01/cases.json'
    new=json.loads(npth.read_text());old=json.loads(opth.read_text());base=new['train']+old['train'];total=len(base);nc=len(new['train'])
    tables=[]
    for near,event in [(False,False),(False,True),(True,False),(True,True)]:
        tables.extend([transform(r,event,near and r['label']==3) if i<nc else copy.deepcopy(r) for i,r in enumerate(base)])
    probe=probes(new['audit'])
    for r in new['audit']:
        if r['condition']=='conflict':
            c=transform(r,True,True);c['condition']='composed_one_role_event_swap';probe.append(c)
    out.mkdir(parents=True)
    for name,data in [('training_variants',tables),('probes',probe)]:
        (out/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    result={'protocol':protocol,'runs':[],'parents':{},'provenance':{'protocol':sha(pp),'runner':sha(__file__),'new_cases':sha(npth),'old_cases':sha(opth),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'training_variants':sha(out/'training_variants.json'),'probes':sha(out/'probes.json'),'numpy':np.__version__}}
    ny=np.array([r['label'] for r in new['train']]);oy=np.array([r['label'] for r in old['train']]);labels=np.concatenate([ny,oy])
    for seed in protocol['seeds']:
        parent=ROOT/f'state/text_weight_pilot/record_set01/{seed}_record_minmax.npz';optimizer=parent.with_name(f'{seed}_record_minmax_optimizer.npz')
        for p in [parent,optimizer]: result['parents'][str(p)]=sha(p)
        for arm in protocol['arms']:
            event=arm in ['event_swap','combined'];near=arm in ['one_role','combined']
            model=RecordSetLearner.load(parent);opt=AdamUpdates.load(optimizer,model.params)
            x,y=encode(model,tables);audit=encode(model,new['audit']);legacy=encode(model,old['audit']);probe_x=encode(model,probe)
            before={'multi':score(model,new['audit'],audit),'legacy':model.measure(*legacy),'probes':score(model,probe,probe_x)}
            rng=np.random.default_rng(seed+protocol['seed_offset']);exposure=np.zeros(len(tables),dtype=int);base_hash=hashlib.sha256()
            for _ in range(protocol['steps']):
                ids=sample(rng,ny,oy);coins=rng.random((64,2))<0.5;base_hash.update(ids.tobytes());base_hash.update(coins.tobytes())
                chosen=variant_indices(ids,nc,labels,coins,event,near,total);np.add.at(exposure,chosen,1)
                _,g=model.gradients(take(x,chosen),y[chosen]);opt.apply(model.params,g);model.updates+=1
            p=out/f'{seed}_{arm}.npz';model.save(p);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            after={'multi':score(model,new['audit'],audit),'legacy':model.measure(*legacy),'probes':score(model,probe,probe_x)}
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'base_schedule_sha256':base_hash.hexdigest(),'exposures_per_variant_index':exposure.tolist(),'class_exposures':[int(exposure[y==c].sum()) for c in range(4)],'variant_exposures':[int(v.sum()) for v in np.split(exposure,4)],'updates':model.updates,'adam_step':opt.step,'checkpoint_sha256':sha(p)})
            print(seed,arm,'multi',round(after['multi']['accuracy'],4),'dup',round(after['multi']['per_condition']['duplicate'],4),'conflict',round(after['multi']['per_condition']['conflict'],4),'legacy',round(after['legacy']['accuracy'],4),'one',round(after['probes']['per_condition']['one_role_conflict'],4),'composed',round(after['probes']['per_condition']['composed_one_role_event_swap'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==h for p,h in result['parents'].items())
    assert result['parents_unchanged']
    for seed in protocol['seeds']: assert len({r['base_schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
