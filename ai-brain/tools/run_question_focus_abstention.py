#!/usr/bin/env python3
"""Paired evidence presence/absence pilot, fixed candidate counts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from run_question_focus_learning import build, QUESTIONS
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.question_focus_learner import QuestionFocusLearner, features
from brain_engine.gradient_updates import AdamUpdates

NULL = '이 글에서 해당 근거를 찾을 수 없음'


def variants():
    docs = build()
    rows = []
    for doc in docs:
        # Same replacement text for all four question kinds within a document.
        replacement = f"이 모임이 예전에 사용한 수첩의 겉면에는 무늬가 {doc['id'] + 2}개 있었습니다."
        for q in doc['questions']:
            for missing in (False, True):
                sentences = list(doc['sentences'])
                if missing:
                    sentences[q['target_sentence']] = replacement
                rows.append({'document': doc['id'], 'split': doc['split'], 'kind': q['kind'],
                             'question': q['question'], 'train_wording_question': QUESTIONS[doc['id'] % 2][q['kind']],
                             'missing': missing, 'sentences': sentences, 'null_candidate': NULL,
                             'target': 5 if missing else q['target_sentence'],
                             'original_target': q['target_sentence']})
    return docs, rows


def arrays(rows):
    sf = np.array([[features(s) for s in r['sentences'] + [NULL]] for r in rows])
    qf = np.array([features(r['question']) for r in rows])
    train_qf = np.array([features(r['train_wording_question']) for r in rows])
    return sf, qf, train_qf, np.array([r['target'] for r in rows])


def metrics(model, sf, questions, y, rows, split):
    ids = [i for i,r in enumerate(rows) if r['split'] == split]
    pred = model.forward(sf[ids], questions[ids])[1].argmax(axis=1)
    present = [j for j,i in enumerate(ids) if not rows[i]['missing']]
    absent = [j for j,i in enumerate(ids) if rows[i]['missing']]
    docs = sorted({rows[i]['document'] for i in ids})
    index = {i:j for j,i in enumerate(ids)}
    pairs = [(index[i],index[i+1]) for i in ids if not rows[i]['missing']]
    return {'answerable_count':len(present),'missing_count':len(absent),
            'answerable_exact':float(np.mean(pred[present]==y[np.array(ids)[present]])),
            'false_abstention':float(np.mean(pred[present]==5)),
            'missing_abstention':float(np.mean(pred[absent]==5)),
            'missing_false_selection':float(np.mean(pred[absent]!=5)),
            'paired_both_correct':float(np.mean([pred[a]==y[ids[a]] and pred[b]==5 for a,b in pairs])),
            'all_four_answerable_correct':float(np.mean([all(pred[j]==y[i] for j,i in enumerate(ids) if rows[i]['document']==d and not rows[i]['missing']) for d in docs])),
            'per_kind_answerable':{k:float(np.mean([pred[j]==y[i] for j,i in enumerate(ids) if rows[i]['kind']==k and not rows[i]['missing']])) for k in QUESTIONS[0]},
            'row_ids':ids,'predictions':pred.tolist()}


def main():
    protocol_path = ROOT/'evaluation/question_focus_abstention_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    output = ROOT/'state/language_understanding/question_focus_abstention01'
    output.mkdir(exist_ok=False)
    docs, rows = variants()
    sf, qf, tqf, y = arrays(rows)
    (output/'cases.json').write_text(json.dumps({'original_documents':docs,'rows':rows},ensure_ascii=False,indent=2)+'\n')
    train_present = np.array([i for i,r in enumerate(rows) if r['split']=='train' and not r['missing']])
    runs=[]
    for seed in protocol['seeds']:
        rng=np.random.default_rng(seed+39000)
        base=rng.choice(train_present,size=(1000,32))
        missing=rng.integers(0,2,(1000,32))
        for arm in protocol['arms']:
            stream=base if arm=='answerable_only' else base+missing
            model=QuestionFocusLearner(seed)
            opt=AdamUpdates(model.params,rate=.003)
            tag=f'{seed}_{arm}'
            model.save(output/(tag+'_initial.npz'))
            counts=np.zeros(len(rows),dtype=int);logs=[]
            for step,ids in enumerate(stream,1):
                np.add.at(counts,ids,1)
                loss,grads=model.loss_grad(sf[ids],qf[ids],y[ids])
                opt.apply(model.params,grads)
                if step==1 or step%100==0:logs.append({'step':step,'loss':loss})
            assert counts.sum()==32000
            assert all(not counts[i] for i,r in enumerate(rows) if r['split']!='train')
            model.save(output/(tag+'_final.npz'));opt.save(output/(tag+'_adam.npz'))
            measured={split:metrics(model,sf,qf,y,rows,split) for split in ('train','development')}
            measured['development_train_question_wording']=metrics(model,sf,tqf,y,rows,'development')
            runs.append({'seed':seed,'arm':arm,'exposures':counts.tolist(),'losses':logs,
                         'base_stream_sha256':hashlib.sha256(base.astype('<i8').tobytes()).hexdigest(),
                         'actual_stream_sha256':hashlib.sha256(stream.astype('<i8').tobytes()).hexdigest(),
                         'metrics':measured})
            print(seed,arm,{k:{m:v[m] for m in ['answerable_exact','false_abstention','missing_abstention','paired_both_correct']} for k,v in measured.items()},flush=True)
    paths=[Path(__file__),protocol_path,ROOT/'tools/run_question_focus_learning.py',ROOT/'brain_engine/question_focus_learner.py',ROOT/'brain_engine/gradient_updates.py']
    result={'protocol':protocol,'runs':runs,
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
