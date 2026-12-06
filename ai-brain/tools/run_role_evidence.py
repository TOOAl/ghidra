#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_evidence_learner import RoleEvidenceLearner
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.gradient_updates import AdamUpdates


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_cases(rows,events):
    result=[];groups=list(dict.fromkeys(r['record_group'] for r in rows))
    for r in rows:
        sender,recipient=r['record_group'].split('->');role=r['claim'].partition(':')[0]
        event=events[groups.index(r['record_group'])%2];other=events[1-events.index(event)]
        claim=f'기록: {event}; '+r['claim']
        sender_field=f'발신자: {sender}';recipient_field=f'수신자: {recipient}'
        queried=sender_field if role=='발신자' else recipient_field
        unqueried=recipient_field if role=='발신자' else sender_field
        known=0 if r['label']==1 else 1
        forms=[('full',f'기록: {event}; {sender_field}; {recipient_field}.',known),
               ('missing_role',f'기록: {event}; {unqueried}.',2),
               ('retained_role',f'기록: {event}; {queried}.',known),
               ('other_event',f'기록: {other}; {sender_field}; {recipient_field}.',2),('empty','',2)]
        for kind,premise,label in forms:
            result.append({'record_group':r['record_group'],'condition':kind,'premise':premise,'claim':claim,'label':label})
    return result


def balanced_indices(rng,y,per_class=21):
    groups=[np.flatnonzero(y==label) for label in range(3)]
    if any(not len(g) for g in groups): raise ValueError('all three classes required')
    return np.concatenate([rng.choice(g,per_class,replace=True) for g in groups])


def score(model,rows,encoded):
    x,y=encoded;result=model.measure(x,y);pred=np.array(result['predictions'])
    unknown=y==2;known=~unknown
    result['per_condition']={kind:{'count':sum(r['condition']==kind for r in rows),
        'accuracy':float((pred[[i for i,r in enumerate(rows) if r['condition']==kind]]==y[[i for i,r in enumerate(rows) if r['condition']==kind]]).mean())}
        for kind in dict.fromkeys(r['condition'] for r in rows)}
    result['unknown_predicted_supported_fraction']=float((pred[unknown]==0).mean()) if unknown.any() else None
    result['unknown_recall']=float((pred[unknown]==2).mean()) if unknown.any() else None
    result['known_incorrectly_unknown_fraction']=float((pred[known]==2).mean()) if known.any() else None
    result['always_unknown_accuracy']=float(unknown.mean())
    result['class_counts']=[int((y==label).sum()) for label in range(3)]
    return result


def encode(model,rows):
    return model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])


def main():
    parser=argparse.ArgumentParser(description='Authored three-way evidence task, not general NLI')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_evidence01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_evidence_protocol.json';protocol=json.loads(pp.read_text())
    cp=ROOT/'state/text_weight_pilot/roles01/corpus.json';corpus=json.loads(cp.read_text())
    cases={k:make_cases(rows,protocol['event_ids']) for k,rows in corpus.items()}
    vocab=['<UNK>']+sorted({c for r in cases['train'] for key in ['premise','claim'] for c in r[key]})
    # Unknown is an evidence label, distinct from the character vocabulary UNK.
    literal={}
    for split,rows in cases.items():
        for r in rows:
            key=(r['premise'],r['claim'])
            if key in literal and literal[key][1]!=r['label']: raise ValueError('conflicting literal labels')
            literal[key]=(split,r['label'])
    parents={s:ROOT/f'state/text_weight_pilot/role_interactions01/position_cross_products_{s}_first8_initial.npz' for s in protocol['seeds']}
    hashes={str(s):sha(p) for s,p in parents.items()}
    out.mkdir(parents=True);(out/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    result={'status':'executed_three_way_authored_evidence_training','protocol':protocol,'runs':[],
        'parent_hashes':hashes,'counts':{k:len(v) for k,v in cases.items()},
        'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'cases_sha256':sha(out/'cases.json'),
        'source_corpus_sha256':sha(cp),'model_sha256':sha(ROOT/'brain_engine/role_evidence_learner.py'),
        'encoder_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
        'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy_version':np.__version__}}
    s=protocol['training']
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            base=RoleInteractionLearner.load(parents[seed]);model=RoleEvidenceLearner(vocab,base,seed)
            fit_rows=cases['train'] if arm=='diverse_unknown' else [r for r in cases['train'] if r['condition'] in ['full','retained_role','empty']]
            x,y=encode(model,fit_rows);encoded={k:encode(model,rows) for k,rows in cases.items()}
            model.save(out/f'{seed}_{arm}_initial.npz')
            before={k:score(model,cases[k],v) for k,v in encoded.items()}
            opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
            for _ in range(s['steps']):
                ids=balanced_indices(model.rng,y,s['per_class_per_batch'])
                _,g=model.gradients(x[ids],y[ids]);opt.apply(model.params,g);model.updates+=1
            stem=f'{seed}_{arm}';path=out/(stem+'.npz');model.save(path);opt.save(out/(stem+'_optimizer.npz'))
            after={k:score(model,cases[k],v) for k,v in encoded.items()}
            fit_pairs={(r['premise'],r['claim']) for r in fit_rows}
            novel=np.array([(r['premise'],r['claim']) not in fit_pairs for r in cases['audit']])
            novel_rows=[r for r,keep in zip(cases['audit'],novel) if keep]
            novel_score=score(model,novel_rows,tuple(v[novel] for v in encoded['audit']))
            overlap_counts={kind:sum((r['premise'],r['claim']) in fit_pairs for r in cases['audit'] if r['condition']==kind) for kind in dict.fromkeys(r['condition'] for r in cases['audit'])}
            result['runs'].append({'seed':seed,'arm':arm,'fit_count':len(fit_rows),'updates':model.updates,
                'before':before,'after':after,'novel_audit':novel_score,'novel_audit_count':len(novel_rows),'audit_literal_overlap_by_condition':overlap_counts,'checkpoint':path.name,'sha256':sha(path),
                'unknown_character_count':{k:sum(model.lookup.get(c,0)==0 for r in rows for key in ['premise','claim'] for c in r[key]) for k,rows in cases.items()}})
            a=after['audit'];print(seed,arm,'acc',round(a['accuracy'],4),'macro',round(a['macro_class_recall'],4),
                'conditions',{k:round(v['accuracy'],4) for k,v in a['per_condition'].items()},flush=True)
    result['parents_unchanged']=all(sha(p)==hashes[str(s)] for s,p in parents.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
