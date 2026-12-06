#!/usr/bin/env python3
"""Synthetic multi-event question/NULL learning probe, never an independent eval.

All labels arise from the generator; no A/B user candidate is used for training.
"""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.question_focus_learner import QuestionFocusLearner,features
from brain_engine.gradient_updates import AdamUpdates

NULL='해당 사건의 근거가 없음'


def examples():
    # Different names/events and surface templates across split. Still authored and inspected.
    names=['가람','나래','다솜','라온','마루','바다','새롬','아람','여울','한결','해담','초롱',
           '노을','달빛','별빛','솔빛']
    rows=[]
    for i,name in enumerate(names):
        other=names[(i+1)%len(names)]
        if i<12:
            a=f'{name}가 도서관에서 독서 모임을 열었다.'
            b=f'{other}가 체육관에서 운동 수업을 열었다.'
            qa=f'도서관에서 독서 모임을 연 사람은 누구인가?'
            qb=f'체육관에서 운동 수업을 연 사람은 누구인가?'
        else:
            a=f'독서 모임은 도서관에서 {name}가 진행했다.'
            b=f'운동 수업은 체육관에서 {other}가 진행했다.'
            qa='독서 모임의 진행자는 누구인가?'
            qb='운동 수업의 진행자는 누구인가?'
        # Deliberately retain a second event, swap order by document.
        sentences=[a,b] if i%2==0 else [b,a]
        for question,target in ((qa,0 if i%2==0 else 1),
                                (qb,1 if i%2==0 else 0),
                                ('수영 강습을 진행한 사람은 누구인가?',2)):
            rows.append({'split':'train' if i<12 else 'development', 'document':i,
                         'sentences':sentences+[NULL],'question':question,'target':target})
    return rows


def arrays(rows):
    sf=np.array([[features(s) for s in r['sentences']] for r in rows])
    qf=np.array([features(r['question']) for r in rows])
    y=np.array([r['target'] for r in rows])
    return sf,qf,y


def measure(model,sf,qf,y,rows,split):
    ids=np.array([i for i,r in enumerate(rows) if r['split']==split])
    pred=model.forward(sf[ids],qf[ids])[1].argmax(axis=1)
    docs=sorted({rows[i]['document'] for i in ids})
    return {'count':len(ids),'joint_accuracy':float(np.mean(pred==y[ids])),
            'all_three_per_document':int(sum(all(pred[j]==y[i] for j,i in enumerate(ids)
                                      if rows[i]['document']==d) for d in docs)),
            'documents':len(docs),
            'null_correct':int(sum(pred[j]==2 for j,i in enumerate(ids) if y[i]==2)),
            'null_total':int(sum(y[ids]==2)),
            'false_abstention':int(sum(pred[j]==2 and y[i]!=2 for j,i in enumerate(ids))),
            'answered_wrong':int(sum(pred[j]!=y[i] and pred[j]!=2 for j,i in enumerate(ids)))}


def audit(steps=300):
    rows=examples();sf,qf,y=arrays(rows)
    train=np.array([i for i,r in enumerate(rows) if r['split']=='train'])
    rng=np.random.default_rng(4102)
    stream=rng.choice(train,size=(steps,24))
    results={}
    for arm in ('question_present','question_masked'):
        model=QuestionFocusLearner(41);opt=AdamUpdates(model.params,rate=.003)
        questions=qf if arm=='question_present' else np.zeros_like(qf)
        for ids in stream:
            _,grads=model.loss_grad(sf[ids],questions[ids],y[ids]);opt.apply(model.params,grads)
        results[arm]={s:measure(model,sf,questions,y,rows,s) for s in ('train','development')}
    return {'origin':'assistant_authored_synthetic_inspected_not_independent',
            'data_rights_external_verified':False,'real_context_understanding':False,
            'steps':steps,'training_rows':len(train),'development_rows':len(rows)-len(train),
            'gold_trigger_supplied':False,'results':results}

if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
