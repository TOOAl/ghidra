#!/usr/bin/env python3
import json,argparse,hashlib
from pathlib import Path
import numpy as np
from run_record_augmentation import ROOT,RecordSetLearner,AdamUpdates,encode,score,take,sha,sample,variant_indices


def head_step(model,x,y):
    pooled,_,p=model.forward(x)
    delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
    return {'out':pooled.T@delta,'bias':delta.sum(axis=0)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_head_probe01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_head_probe_protocol.json';protocol=json.loads(pp.read_text());source=ROOT/'state/text_weight_pilot/record_augmentation01'
    paths={'train':source/'training_variants.json','probe':source/'probes.json','new':ROOT/'state/text_weight_pilot/multi_evidence01/cases.json','old':ROOT/'state/text_weight_pilot/role_evidence01/cases.json'}
    tables=json.loads(paths['train'].read_text());probe=json.loads(paths['probe'].read_text());new=json.loads(paths['new'].read_text());old=json.loads(paths['old'].read_text())
    ny=np.array([r['label'] for r in new['train']]);oy=np.array([r['label'] for r in old['train']]);labels=np.concatenate([ny,oy]);total=len(labels)
    result={'protocol':protocol,'runs':[],'parents':{},'provenance':{'runner':sha(__file__),'protocol':sha(pp),'sources':{k:sha(p) for k,p in paths.items()},'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    for seed in protocol['seeds']:
        parent=source/f'{seed}_combined.npz';result['parents'][str(parent)]=sha(parent)
        for arm in protocol['arms']:
            model=RecordSetLearner.load(parent);initial_updates=model.updates
            frozen={k:v.copy() for k,v in model.params.items() if k not in ['out','bias']}
            train=encode(model,tables);audit=encode(model,new['audit']);legacy=encode(model,old['audit']);px=encode(model,probe)
            def measure():
                return {'train_table':model.measure(*train),'multi':score(model,new['audit'],audit),'legacy':model.measure(*legacy),'probes':score(model,probe,px)}
            before=measure();params={k:v for k,v in model.params.items() if arm=='full' or k in ['out','bias']};opt=AdamUpdates(params,rate=0.001)
            rng=np.random.default_rng(seed+4700);digest=hashlib.sha256();counts=np.zeros(len(tables),dtype=int)
            for _ in range(protocol['steps']):
                ids=sample(rng,ny,oy);coins=rng.random((64,2))<0.5;chosen=variant_indices(ids,len(ny),labels,coins,True,True,total)
                digest.update(chosen.tobytes());np.add.at(counts,chosen,1);x=take(train[0],chosen);y=train[1][chosen]
                g=head_step(model,x,y) if arm=='head_only' else model.gradients(x,y)[1]
                opt.apply(params,g);model.updates+=1
            unchanged=all(np.array_equal(v,model.params[k]) for k,v in frozen.items())
            if arm=='head_only' and not unchanged: raise RuntimeError('frozen encoder changed')
            p=out/f'{seed}_{arm}.npz';model.save(p);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            after=measure();entry={'seed':seed,'arm':arm,'before':before,'after':after,'encoder_unchanged':unchanged,'base_updates':initial_updates,'updates':model.updates,'adam_step':opt.step,'schedule_sha256':digest.hexdigest(),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'exposures_per_variant_index':counts.tolist(),'checkpoint_sha256':sha(p)}
            result['runs'].append(entry)
            print(seed,arm,'train',round(after['train_table']['accuracy'],4),'multi',round(after['multi']['accuracy'],4),'legacy',round(after['legacy']['accuracy'],4),'one',round(after['probes']['per_condition']['one_role_conflict'],4),'composed',round(after['probes']['per_condition']['composed_one_role_event_swap'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==h for p,h in result['parents'].items());assert result['parents_unchanged']
    for seed in protocol['seeds']: assert len({r['schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
