#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,sys,argparse,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.multi_evidence_learner import MultiEvidenceLearner
from brain_engine.role_evidence_learner import RoleEvidenceLearner
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.typed_evidence import evaluate,check_prediction,STATES


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(records):
    return '\n'.join('기록: '+r['event']+'; '+'; '.join(f'{k}: {v}' for k,v in r['fields'].items())+'.' for r in records)


def make_cases(source):
    rows=[]
    for r in source:
        sender,recipient=r['record_group'].split('->');role,value=r['claim'].rstrip('.').split(': ')
        claim={'event':'가','role':role,'value':value}
        full={'id':'r1','event':'가','fields':{'발신자':sender,'수신자':recipient}}
        other={'id':'r2','event':'나','fields':{'발신자':recipient,'수신자':sender}}
        conflict={'id':'r3','event':'가','fields':{'발신자':recipient,'수신자':sender}}
        partial={'id':'r4','event':'가','fields':{k:v for k,v in full['fields'].items() if k!=role}}
        duplicate=dict(full,id='r5')
        variants={'single':[full],'distractor_first':[other,full],'distractor_last':[full,other],
                  'only_other_event':[other],'missing_role':[partial],'empty':[],
                  'conflict':[full,conflict],'duplicate':[full,duplicate]}
        for kind,records in variants.items():
            state=evaluate(records,claim)['state']
            rows.append({'condition':kind,'records':records,'claim_fields':claim,'premise':render(records),
              'claim':f'기록: 가; {role}: {value}.','label':STATES.index(state)})
    return rows


def encode(model,rows):
    return model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])


def score(model,rows,data):
    result=model.measure(*data);pred=np.array(result['predictions']);y=data[1]
    result['per_condition']={k:float((pred[[i for i,r in enumerate(rows) if r['condition']==k]]==y[[i for i,r in enumerate(rows) if r['condition']==k]]).mean()) for k in dict.fromkeys(r['condition'] for r in rows)}
    checks=[check_prediction(r['records'],r['claim_fields'],STATES[p]) for r,p in zip(rows,pred)]
    accepted=sum(c['status']=='checked' for c in checks)
    result['typed_guard']={'accepted':accepted,'blocked':len(rows)-accepted,'coverage':accepted/len(rows),
       'accuracy_accepted':1.0 if accepted else None,'limit':'Tautological typed-reference check sharing label generator; not learned or independent hallucination prevention'}
    return result


def main():
    parser=argparse.ArgumentParser(description='Learned4-way text judgment and separate exact typed guard')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/multi_evidence01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/multi_evidence_protocol.json';protocol=json.loads(pp.read_text())
    source=ROOT/'state/text_weight_pilot/roles01/corpus.json';old=json.loads(source.read_text())
    cases={k:make_cases(v) for k,v in old.items()}
    vocab=['<UNK>']+sorted({c for r in cases['train'] for field in ['premise','claim'] for c in r[field]})
    fit_keys={(r['premise'],r['claim']) for r in cases['train']}
    mask=np.array([(r['premise'],r['claim']) not in fit_keys for r in cases['audit']])
    novel=[r for r,keep in zip(cases['audit'],mask) if keep]
    # Contradictory records have a conflict label, not contradictory annotations.
    labels={}
    for rows in cases.values():
        for r in rows:
            key=(r['premise'],r['claim'])
            if key in labels and labels[key]!=r['label']: raise ValueError('inconsistent literal labels')
            labels[key]=r['label']
    parents={s:ROOT/f'state/text_weight_pilot/role_evidence01/{s}_diverse_unknown.npz' for s in protocol['seeds']}
    hashes={str(s):sha(p) for s,p in parents.items()}
    legacy_path=ROOT/'state/text_weight_pilot/role_evidence01/cases.json';legacy=json.loads(legacy_path.read_text())['audit']
    out.mkdir(parents=True);(out/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    result={'status':'executed4class_training_with_scoped_typed_reference_guard','protocol':protocol,'runs':[],
      'counts':{k:len(v) for k,v in cases.items()},'novel_audit_count':len(novel),'parent_hashes':hashes,
      'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'source_sha256':sha(source),
        'cases_sha256':sha(out/'cases.json'),'legacy_cases_sha256':sha(legacy_path),
        'model_sha256':sha(ROOT/'brain_engine/multi_evidence_learner.py'),'guard_sha256':sha(ROOT/'brain_engine/typed_evidence.py'),
        'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy_version':np.__version__}}
    s=protocol['training']
    for seed in protocol['seeds']:
        parent=RoleEvidenceLearner.load(parents[seed]);model=MultiEvidenceLearner(vocab,parent,seed)
        data={k:encode(model,v) for k,v in cases.items()};x,y=data['train']
        groups=[np.flatnonzero(y==c) for c in range(4)]
        before={k:score(model,cases[k],v) for k,v in data.items()}
        legacy_before=parent.measure(*encode(parent,legacy))
        extended_before=model.measure(*encode(model,legacy))
        model.save(out/f'{seed}_initial.npz')
        opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
        for _ in range(s['steps']):
            ids=np.concatenate([model.rng.choice(g,s['per_class'],replace=True) for g in groups])
            _,g=model.gradients(x[ids],y[ids]);opt.apply(model.params,g);model.updates+=1
        path=out/f'{seed}_trained.npz';model.save(path);opt.save(out/f'{seed}_optimizer.npz')
        after={k:score(model,cases[k],v) for k,v in data.items()}
        row={'seed':seed,'before':before,'after':after,'novel_audit':score(model,novel,tuple(v[mask] for v in data['audit'])),
            'legacy_parent':legacy_before,'legacy_expanded_initial':extended_before,'legacy_after':model.measure(*encode(model,legacy)),
            'checkpoint':path.name,'sha256':sha(path),'updates':model.updates,
            'unknown_audit_characters':sum(model.lookup.get(c,0)==0 for r in cases['audit'] for k in ['premise','claim'] for c in r[k])}
        result['runs'].append(row)
        print(seed,'accuracy',round(after['audit']['accuracy'],4),'macro',round(after['audit']['macro_recall'],4),
              'conditions',after['audit']['per_condition'],'legacy',round(row['legacy_after']['accuracy'],4),flush=True)
    result['parents_unchanged']=all(sha(p)==hashes[str(s)] for s,p in parents.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
