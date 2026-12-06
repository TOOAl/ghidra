#!/usr/bin/env python3
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np
from run_record_augmentation import ROOT,RecordSetLearner,AdamUpdates,encode,take,sha,transform
from run_multi_evidence import make_cases
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.role_evidence_learner import RoleEvidenceLearner
from brain_engine.multi_evidence_learner import MultiEvidenceLearner
from run_record_representation_diagnostics import set_keys


def text_key(row):
    return row['claim'],tuple(sorted(set(row['premise'].split('\n')))) if row['premise'] else ()


def pair_id(source): return '|'.join(sorted(source['record_group'].split('->')))


def split_cases(source):
    partitions={'train':{},'development':{}};groups={'train':set(),'development':set()}
    for row in source:
        pair=pair_id(row);part='development' if int(hashlib.sha256(pair.encode()).hexdigest(),16)%4==0 else 'train'
        groups[part].add(pair)
        for r in make_cases([row]):
            for event,near in [(False,False),(True,False),(False,True),(True,True)]:
                if near and r['label']!=3: continue
                v=transform(r,event,near);v['pair_group']=pair
                v['condition']=('event_' if event else '')+('near_' if near else '')+r['condition']
                key=(v['premise'],v['claim'])
                if key not in partitions[part]: partitions[part][key]=v
                elif partitions[part][key]['label']!=v['label']: raise ValueError('contradictory literal labels')
    shared={text_key(r) for r in partitions['train'].values()}&{text_key(r) for r in partitions['development'].values()}
    clean={k:[r for r in v.values() if text_key(r) not in shared] for k,v in partitions.items()}
    return clean,{'pair_groups':{k:sorted(v) for k,v in groups.items()},'shared_canonical_text_keys_removed':len(shared),'before_counts':{k:len(v) for k,v in partitions.items()},'after_counts':{k:len(v) for k,v in clean.items()}}


def fresh(vocab,seed):
    base=RoleInteractionLearner(vocab,seed=seed)
    return MultiEvidenceLearner(vocab,RoleEvidenceLearner(vocab,base,seed),seed)


def breakdown(rows,measurement):
    pred=measurement['predictions'];out={}
    for field in ['role','event','condition','pair']:
        buckets={}
        for r,p in zip(rows,pred):
            key=r['claim_fields'][field] if field in ['role','event'] else r['condition'] if field=='condition' else r.get('pair_group','|'.join(sorted({v for rec in r['records'] for v in rec['fields'].values()})))
            count=buckets.setdefault(key,[0,0]);count[0]+=int(p==r['label']);count[1]+=1
        out[field]={k:{'correct':v[0],'count':v[1],'accuracy':v[0]/v[1]} for k,v in sorted(buckets.items())}
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_pair_split01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/record_pair_split_protocol.json';protocol=json.loads(pp.read_text());source_path=ROOT/'state/text_weight_pilot/roles01/corpus.json';source=json.loads(source_path.read_text());cases,accounting=split_cases(source['train']+source['audit'])
    vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
    m=fresh(vocab,7);keys={k:set(set_keys(encode(RecordSetLearner(m),v)[0])) for k,v in cases.items()};encoded_overlap=len(keys['train']&keys['development'])
    if encoded_overlap: raise ValueError('Encoded cross-split collision; revise protocol before training')
    accounting['canonical_encoded_overlap']=encoded_overlap;accounting['oov_development_chars']=sorted({c for r in cases['development'] for f in ['premise','claim'] for c in r[f]}-set(vocab))
    out.mkdir(parents=True);(out/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    result={'protocol':protocol,'accounting':accounting,'runs':[],'observed_combined_breakdown':[],'provenance':{'protocol':sha(pp),'runner':sha(__file__),'source':sha(source_path),'cases':sha(out/'cases.json'),'model':sha(ROOT/'brain_engine/record_set_learner.py'),'numpy':np.__version__}}
    # Existing model diagnostic is separate from the scratch split experiment.
    old_probe=ROOT/'state/text_weight_pilot/record_augmentation01/probes.json';oldrows=json.loads(old_probe.read_text())
    for seed in protocol['seeds']:
        oldpath=old_probe.parent/f'{seed}_combined.npz';oldmodel=RecordSetLearner.load(oldpath);measurement=oldmodel.measure(*encode(oldmodel,oldrows))
        result['observed_combined_breakdown'].append({'seed':seed,'model_sha256':sha(oldpath),'probes_sha256':sha(old_probe),'breakdown':breakdown(oldrows,measurement)})
        for arm in protocol['arms']:
            base=fresh(vocab,seed);model=base if arm=='flat' else RecordSetLearner(base)
            initial_sha={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in model.params.items()};model.save(out/f'{seed}_{arm}_initial.npz')
            train=encode(model,cases['train']);dev=encode(model,cases['development']);before={'train':model.measure(*train),'development':model.measure(*dev)}
            opt=AdamUpdates(model.params,rate=protocol['rate']);rng=np.random.default_rng(seed+5700);digest=hashlib.sha256();exposure=np.zeros(len(train[1]),dtype=int)
            pools=[np.flatnonzero(train[1]==c) for c in range(4)]
            if not all(len(p) for p in pools): raise ValueError('class missing')
            for _ in range(protocol['steps']):
                ids=np.concatenate([rng.choice(p,16) for p in pools]);digest.update(ids.tobytes());np.add.at(exposure,ids,1)
                _,g=model.gradients(take(train[0],ids),train[1][ids]);opt.apply(model.params,g);model.updates+=1
            path=out/f'{seed}_{arm}.npz';model.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz')
            after={'train':model.measure(*train),'development':model.measure(*dev)}
            result['runs'].append({'seed':seed,'arm':arm,'initial_parameter_hashes':initial_sha,'before':before,'after':after,'development_breakdown':breakdown(cases['development'],after['development']),'sample_schedule_sha256':digest.hexdigest(),'exposures_per_train_row':exposure.tolist(),'class_exposures':[int(exposure[train[1]==c].sum()) for c in range(4)],'checkpoint_sha256':sha(path),'adam_step':opt.step,'updates':model.updates})
            print(seed,arm,'train',round(after['train']['accuracy'],4),'held_pair_dev',round(after['development']['accuracy'],4),flush=True)
    for seed in protocol['seeds']: assert len({r['sample_schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(accounting,flush=True)


if __name__=='__main__': main()
