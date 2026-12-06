#!/usr/bin/env python3
"""Training-only intent supervision versus exactly reproduced selection baseline."""
import hashlib
import json
from pathlib import Path
import numpy as np
from run_question_focus_abstention import ROOT, variants, arrays, metrics, QuestionFocusLearner, AdamUpdates
from run_question_focus_learning import QUESTIONS, features

from run_question_paraphrase import question_pool, validate_phrases, HELD
from brain_engine.intent_interface import QuestionIntent, IntentInterface


def main():
    protocol_path=ROOT/'evaluation/intent_interface_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    output=ROOT/'state/language_understanding/intent_interface01'
    output.mkdir(exist_ok=False)
    docs,rows=variants();sf,qf,tqf,y=arrays(rows)
    phrases=question_pool();phrase_audit=validate_phrases()
    pool_features=np.array([[features(text) for text in phrases[row['kind']]] for row in rows])
    heldq=np.array([features(HELD[row['kind']]) for row in rows])
    (output/'cases.json').write_text(json.dumps({'original_documents':docs,'rows':rows,'train_question_pool':phrases,'held_question_wording':HELD,'phrase_audit':phrase_audit},ensure_ascii=False,indent=2)+'\n')
    train=np.array([i for i,r in enumerate(rows) if r['split']=='train' and not r['missing']])
    kind_names=['purpose','reason','time','place']
    kinds=np.array([kind_names.index(row['kind']) for row in rows])
    runs=[];stage1=[]
    classifier_q=np.array([features(text) for kind in kind_names for text in phrases[kind]])
    classifier_y=np.repeat(np.arange(4),4)
    for seed in protocol['seeds']:
        classifier=QuestionIntent(seed)
        classifier.save(output/f'{seed}_intent_initial.npz')
        intent_opt=AdamUpdates(classifier.params,rate=.003)
        intent_stream=np.random.default_rng(seed+48000).integers(0,16,(1000,32))
        for ids in intent_stream:
            intent_loss,intent_grad=classifier.loss_grad(classifier_q[ids],classifier_y[ids])
            intent_opt.apply(classifier.params,intent_grad)
        classifier.save(output/f'{seed}_intent_final.npz');intent_opt.save(output/f'{seed}_intent_adam.npz')
        frozen_before={k:v.copy() for k,v in classifier.params.items()}
        intent_measures={}
        for label,qarray,split in [('train',qf,'train'),('development',qf,'development'),('development_fresh',heldq,'development')]:
            subset=[i for i,row in enumerate(rows) if row['split']==split and not row['missing']]
            prediction=classifier.forward(qarray[subset])[1].argmax(axis=1)
            intent_measures[label]={'accuracy':float(np.mean(prediction==kinds[subset])),'predictions':prediction.tolist(),'row_ids':subset}
        stage1.append({'seed':seed,'metrics':intent_measures,'train_pool_accuracy':float(np.mean(classifier.forward(classifier_q)[1].argmax(axis=1)==classifier_y)),'sample_sha256':hashlib.sha256(intent_stream.astype('<i8').tobytes()).hexdigest(),'exposures':np.bincount(intent_stream.ravel(),minlength=16).tolist()})
        rng=np.random.default_rng(seed+39000)
        base=rng.choice(train,size=(1000,32));missing=rng.integers(0,2,(1000,32));stream=base+missing
        choices=np.random.default_rng(seed+42000).integers(0,4,(1000,32))
        for arm in protocol['arms']:
            model=IntentInterface(seed,arm,classifier);opt=AdamUpdates(model.params,rate=.003)
            tag=f'{seed}_{arm}';model.save(output/(tag+'_initial.npz'))
            counts=np.zeros(len(rows),dtype=int);phrase_counts=np.zeros((len(rows),4),dtype=int);logs=[]
            question_stream=hashlib.sha256()
            for step,ids in enumerate(stream,1):
                chosen=choices[step-1];batchq=pool_features[ids,chosen]
                np.add.at(phrase_counts,(ids,chosen),1)
                np.add.at(counts,ids,1);question_stream.update(batchq.astype('<f8').tobytes())
                loss,grad=model.loss_grad(sf[ids],batchq,y[ids]);opt.apply(model.params,grad)
                if step==1 or step%100==0:
                    logs.append({'step':step,'loss':loss})
            assert counts.sum()==32000 and all(not counts[i] for i,r in enumerate(rows) if r['split']!='train')
            measured={split:metrics(model,sf,qf,y,rows,split) for split in ('train','development')}
            measured['development_train_question_wording']=metrics(model,sf,tqf,y,rows,'development')
            measured['development_fresh_question_wording']=metrics(model,sf,heldq,y,rows,'development')
            # Every fixed training phrase is measured; do not pick best wording.
            measured_pool={str(k):metrics(model,sf,pool_features[:,k],y,rows,'train') for k in range(4)}
            assert all(np.array_equal(frozen_before[k],v) for k,v in classifier.params.items())
            model.save(output/(tag+'_final.npz'));opt.save(output/(tag+'_adam.npz'))
            runs.append({'seed':seed,'arm':arm,'metrics':measured,'training_each_pool_wording':measured_pool,
                         'exposures':counts.tolist(),'phrase_exposures':phrase_counts.tolist(),'losses':logs,
                         'sample_sha256':hashlib.sha256(stream.astype('<i8').tobytes()).hexdigest(),
                         'question_stream_sha256':question_stream.hexdigest(),'frozen_classifier_unchanged':True})
            print(seed,arm,{k:{m:v[m] for m in ['answerable_exact','false_abstention','missing_abstention','paired_both_correct']} for k,v in measured.items()},flush=True)
    paths=[Path(__file__),protocol_path,ROOT/'tools/run_question_paraphrase.py',ROOT/'brain_engine/intent_interface.py',ROOT/'tools/run_question_focus_abstention.py',ROOT/'tools/run_question_focus_learning.py',ROOT/'brain_engine/question_focus_learner.py',ROOT/'brain_engine/gradient_updates.py']
    result={'protocol':protocol,'stage1':stage1,'runs':runs,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
