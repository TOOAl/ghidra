#!/usr/bin/env python3
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from run_record_pair_split import ROOT,RecordSetLearner,AdamUpdates,encode,take,sha,set_keys,breakdown
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.role_evidence_learner import RoleEvidenceLearner
from brain_engine.multi_evidence_learner import MultiEvidenceLearner
from run_role_diagnostics import collisions


def fresh(vocab,seed,bins):
    base=RoleInteractionLearner(vocab,bins=bins,seed=seed)
    return RecordSetLearner(MultiEvidenceLearner(vocab,RoleEvidenceLearner(vocab,base,seed),seed))


def location_summary(rows,bins):
    # Describe character partition only. No role/value parsing enters model.
    lengths=[len(text) for r in rows for text in r['premise'].split('\n')+[r['claim']] if text]
    return {'nonempty_texts':len(lengths),'min_chars':min(lengths),'max_chars':max(lengths),
            'mean_chars_per_bin':float(np.mean(lengths)/bins)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_resolution01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_resolution_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';cases=json.loads(cp.read_text())
    vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
    result={'protocol':protocol,'runs':[],'encoding':{},'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    for bins in protocol['bins']:
        model=fresh(vocab,7,bins);encoded={k:encode(model,v) for k,v in cases.items()};keys={k:set_keys(v[0]) for k,v in encoded.items()}
        overlap=len(set(keys['train'])&set(keys['development']))
        if overlap: raise ValueError('encoding split overlap')
        result['encoding'][str(bins)]={'overlap':overlap,'collisions':{k:collisions(keys[k],v[1]) for k,v in encoded.items()},'train_locations':location_summary(cases['train'],bins)}
        for seed in protocol['seeds']:
            model=fresh(vocab,seed,bins);model.save(out/f'{seed}_{bins}_initial.npz');train=encode(model,cases['train']);dev=encode(model,cases['development'])
            before={'train':model.measure(*train),'development':model.measure(*dev)}
            opt=AdamUpdates(model.params,rate=protocol['rate']);rng=np.random.default_rng(seed+protocol['schedule_seed_offset']);digest=hashlib.sha256();counts=np.zeros(len(train[1]),dtype=int);pools=[np.flatnonzero(train[1]==c) for c in range(4)]
            for _ in range(protocol['steps']):
                ids=np.concatenate([rng.choice(p,16) for p in pools]);digest.update(ids.tobytes());np.add.at(counts,ids,1)
                _,g=model.gradients(take(train[0],ids),train[1][ids]);opt.apply(model.params,g);model.updates+=1
            path=out/f'{seed}_{bins}.npz';model.save(path);opt.save(out/f'{seed}_{bins}_optimizer.npz');after={'train':model.measure(*train),'development':model.measure(*dev)}
            result['runs'].append({'seed':seed,'bins':bins,'parameters':sum(v.size for v in model.params.values()),'before':before,'after':after,'development_breakdown':breakdown(cases['development'],after['development']),'schedule_sha256':digest.hexdigest(),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'exposures_per_train_row':counts.tolist(),'checkpoint_sha256':sha(path),'updates':model.updates,'adam_step':opt.step})
            print(seed,bins,'params',result['runs'][-1]['parameters'],'train',round(after['train']['accuracy'],4),'dev',round(after['development']['accuracy'],4),flush=True)
    for seed in protocol['seeds']: assert len({r['schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    result['cases_unchanged']=sha(cp)==result['provenance']['cases'];assert result['cases_unchanged']
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
