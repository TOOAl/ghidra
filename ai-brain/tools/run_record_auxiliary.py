#!/usr/bin/env python3
import argparse,copy,json,hashlib
from pathlib import Path
import numpy as np
from run_record_pair_split import ROOT,fresh,RecordSetLearner,AdamUpdates,encode,take,sha,text_key,breakdown,set_keys
from run_record_single_focus import single_confusion
from run_multi_evidence import render
from brain_engine.typed_evidence import evaluate,STATES


def make_auxiliary(train,development):
    blocked={text_key(r) for r in development};unique={};dropped=set()
    for row in train:
        for record in row['records']:
            r=copy.deepcopy(row);r['records']=[copy.deepcopy(record)];r['premise']=render(r['records']);r['condition']='aux_record'
            r['label']=STATES.index(evaluate(r['records'],r['claim_fields'])['state'])
            if r['label']==3: raise ValueError('unexpected singleton conflict')
            key=(r['premise'],r['claim'])
            if text_key(r) in blocked: dropped.add(key);continue
            if key in unique and unique[key]['label']!=r['label']:raise ValueError('auxiliary label collision')
            unique[key]=r
    return list(unique.values()),{'unique_auxiliary_rows':len(unique),'blocked_literal_pairs':len(dropped)}


def draw(rng,y):return np.concatenate([rng.choice(np.flatnonzero(y==c),16) for c in range(4)])


def blend(first,second):return {k:(first[k]+second[k])/2 for k in first}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_auxiliary01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_auxiliary_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';cases=json.loads(cp.read_text());aux,accounting=make_auxiliary(cases['train'],cases['development'])
    vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]});initial=RecordSetLearner(fresh(vocab,7))
    aux_keys=set(set_keys(encode(initial,aux)[0]));dev_keys=set(set_keys(encode(initial,cases['development'])[0]));accounting['canonical_encoded_development_overlap']=len(aux_keys&dev_keys)
    if aux_keys&dev_keys: raise ValueError('auxiliary encoded development overlap')
    # Auxiliary stream contains singleton three-state supervision + main conflict.
    second_rows=aux+[copy.deepcopy(r) for r in cases['train'] if r['label']==3]
    out.mkdir(parents=True);(out/'auxiliary_cases.json').write_text(json.dumps(aux,ensure_ascii=False,indent=2)+'\n')
    result={'protocol':protocol,'accounting':accounting,'runs':[],'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'auxiliary':sha(out/'auxiliary_cases.json'),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            m=RecordSetLearner(fresh(vocab,seed));train=encode(m,cases['train']);dev=encode(m,cases['development']);ax=encode(m,aux);second=encode(m,second_rows) if arm=='record_auxiliary' else train
            m.save(out/f'{seed}_{arm}_initial.npz')
            def measure():
                d=m.measure(*dev)
                return {'train':m.measure(*train),'auxiliary':m.measure(*ax),'development':d,'single_development':single_confusion(cases['development'],d),'breakdown':breakdown(cases['development'],d)}
            before=measure();opt=AdamUpdates(m.params,rate=protocol['rate']);rng=np.random.default_rng(seed+protocol['sampling_seed_offset']);other=np.random.default_rng(seed+9700);counts=np.zeros(len(train[1]),dtype=int);second_counts=np.zeros(len(second[1]),dtype=int);digest=hashlib.sha256()
            for _ in range(protocol['steps']):
                ids=draw(rng,train[1]);jds=draw(other,second[1]);digest.update(ids.tobytes());np.add.at(counts,ids,1);np.add.at(second_counts,jds,1)
                _,g=m.gradients(take(train[0],ids),train[1][ids]);_,h=m.gradients(take(second[0],jds),second[1][jds]);opt.apply(m.params,blend(g,h));m.updates+=1
            path=out/f'{seed}_{arm}.npz';m.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz');after=measure()
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'main_schedule_sha256':digest.hexdigest(),'main_exposures_per_row':counts.tolist(),'second_exposures_per_row':second_counts.tolist(),'total_class_exposures':[int(counts[train[1]==c].sum()+second_counts[second[1]==c].sum()) for c in range(4)],'updates':m.updates,'adam_step':opt.step,'checkpoint_sha256':sha(path)})
            print(seed,arm,'train',round(after['train']['accuracy'],4),'aux',round(after['auxiliary']['accuracy'],4),'dev',round(after['development']['accuracy'],4),'single',round(after['single_development']['accuracy'],4),'false_conflict',round(after['single_development']['false_conflict_fraction'],4),flush=True)
    for seed in protocol['seeds']:assert len({r['main_schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    result['cases_unchanged']=sha(cp)==result['provenance']['cases'];assert result['cases_unchanged']
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(accounting,flush=True)


if __name__=='__main__':main()
