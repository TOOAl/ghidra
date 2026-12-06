#!/usr/bin/env python3
"""Controlled question-only wording augmentation, fixed evidence and labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
from run_question_focus_abstention import ROOT, variants, arrays, metrics, QuestionFocusLearner, AdamUpdates
from run_question_focus_learning import QUESTIONS, features

NEW_TRAIN = [
 {'purpose':'독자에게 어떤 일을 요청하고 있나요?', 'reason':'어떤 까닭에 활동을 마련했나요?', 'time':'제출을 마쳐야 할 때는 언제인가요?', 'place':'자료를 내야 하는 곳은 어디인가요?'},
 {'purpose':'이 글을 통해 해 달라고 하는 일은 무엇인가요?', 'reason':'활동 준비의 계기가 된 사정은 무엇인가요?', 'time':'자료 제출의 마감은 언제로 정해졌나요?', 'place':'제출물을 가져갈 곳을 알려 주세요.'}]
HELD = {'purpose':'안내문을 읽은 사람이 하기를 바라는 일은 무엇인가요?',
        'reason':'이번 활동을 시작하게 된 까닭을 알려 주세요.',
        'time':'자료를 늦어도 어느 때까지 내면 되나요?',
        'place':'자료를 접수하는 위치를 알려 주세요.'}


def question_pool():
    return {kind:[q[kind] for q in [QUESTIONS[0],QUESTIONS[1],*NEW_TRAIN]] for kind in QUESTIONS[0]}


def validate_phrases():
    pool=question_pool()
    train={s for phrases in pool.values() for s in phrases}
    held={q[k] for q in QUESTIONS[2:] for k in q}|set(HELD.values())
    if train & held:
        raise ValueError('question phrase leakage')
    if any(len(set(v))!=4 for v in pool.values()):
        raise ValueError('duplicate training phrases')
    return {'train_unique':len(train),'evaluation_unique':len(held),'exact_overlap':0,
            'semantic_status':'assistant-authored same-kind labels, not independently certified'}


def main():
    protocol_path=ROOT/'evaluation/question_paraphrase_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    output=ROOT/'state/language_understanding/question_paraphrase01'
    output.mkdir(exist_ok=False)
    docs,rows=variants();sf,qf,tqf,y=arrays(rows)
    phrases=question_pool();phrase_audit=validate_phrases()
    pool_features=np.array([[features(text) for text in phrases[row['kind']]] for row in rows])
    heldq=np.array([features(HELD[row['kind']]) for row in rows])
    (output/'cases.json').write_text(json.dumps({'original_documents':docs,'rows':rows,'train_question_pool':phrases,'held_question_wording':HELD,'phrase_audit':phrase_audit},ensure_ascii=False,indent=2)+'\n')
    train=np.array([i for i,r in enumerate(rows) if r['split']=='train' and not r['missing']])
    prior=json.loads((ROOT/'state/language_understanding/question_focus_abstention01/results.json').read_text())
    runs=[]
    for seed in protocol['seeds']:
        rng=np.random.default_rng(seed+39000)
        base=rng.choice(train,size=(1000,32));missing=rng.integers(0,2,(1000,32));stream=base+missing
        choices=np.random.default_rng(seed+42000).integers(0,4,(1000,32))
        for arm in protocol['arms']:
            model=QuestionFocusLearner(seed);opt=AdamUpdates(model.params,rate=.003)
            tag=f'{seed}_{arm}';model.save(output/(tag+'_initial.npz'))
            counts=np.zeros(len(rows),dtype=int);phrase_counts=np.zeros((len(rows),4),dtype=int);logs=[]
            question_stream=hashlib.sha256()
            for step,ids in enumerate(stream,1):
                if arm=='original_question':
                    batchq=qf[ids]
                else:
                    chosen=choices[step-1];batchq=pool_features[ids,chosen]
                    np.add.at(phrase_counts,(ids,chosen),1)
                np.add.at(counts,ids,1);question_stream.update(batchq.astype('<f8').tobytes())
                loss,grad=model.loss_grad(sf[ids],batchq,y[ids]);opt.apply(model.params,grad)
                if step==1 or step%100==0:logs.append({'step':step,'loss':loss})
            assert counts.sum()==32000 and all(not counts[i] for i,r in enumerate(rows) if r['split']!='train')
            measured={split:metrics(model,sf,qf,y,rows,split) for split in ('train','development')}
            measured['development_train_question_wording']=metrics(model,sf,tqf,y,rows,'development')
            reproduction=None
            if arm=='original_question':
                old=next(r for r in prior['runs'] if r['seed']==seed and r['arm']=='mixed_missing')
                reproduction=all([measured==old['metrics'],counts.tolist()==old['exposures'],logs==old['losses']])
                if not reproduction:raise AssertionError('baseline reproduction failed')
            measured['development_fresh_question_wording']=metrics(model,sf,heldq,y,rows,'development')
            # Every fixed training phrase is measured; do not pick best wording.
            measured_pool={str(k):metrics(model,sf,pool_features[:,k],y,rows,'train') for k in range(4)}
            model.save(output/(tag+'_final.npz'));opt.save(output/(tag+'_adam.npz'))
            runs.append({'seed':seed,'arm':arm,'metrics':measured,'training_each_pool_wording':measured_pool,
                         'exposures':counts.tolist(),'phrase_exposures':phrase_counts.tolist(),'losses':logs,
                         'sample_sha256':hashlib.sha256(stream.astype('<i8').tobytes()).hexdigest(),
                         'question_stream_sha256':question_stream.hexdigest(),'prior_baseline_exact':reproduction})
            print(seed,arm,{k:{m:v[m] for m in ['answerable_exact','false_abstention','missing_abstention','paired_both_correct']} for k,v in measured.items()},flush=True)
    paths=[Path(__file__),protocol_path,ROOT/'tools/run_question_focus_abstention.py',ROOT/'tools/run_question_focus_learning.py',ROOT/'brain_engine/question_focus_learner.py',ROOT/'brain_engine/gradient_updates.py']
    result={'protocol':protocol,'runs':runs,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
