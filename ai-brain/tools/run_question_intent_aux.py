#!/usr/bin/env python3
"""Training-only intent supervision versus exactly reproduced selection baseline."""
import hashlib
import json
from pathlib import Path
import numpy as np
from run_question_focus_abstention import ROOT, variants, arrays, metrics, QuestionFocusLearner, AdamUpdates
from run_question_focus_learning import QUESTIONS, features

from run_question_paraphrase import question_pool, validate_phrases, HELD
from brain_engine.question_intent_aux import IntentAuxLearner


def main():
    protocol_path=ROOT/'evaluation/question_intent_aux_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    output=ROOT/'state/language_understanding/question_intent_aux01'
    output.mkdir(exist_ok=False)
    docs,rows=variants();sf,qf,tqf,y=arrays(rows)
    phrases=question_pool();phrase_audit=validate_phrases()
    pool_features=np.array([[features(text) for text in phrases[row['kind']]] for row in rows])
    heldq=np.array([features(HELD[row['kind']]) for row in rows])
    (output/'cases.json').write_text(json.dumps({'original_documents':docs,'rows':rows,'train_question_pool':phrases,'held_question_wording':HELD,'phrase_audit':phrase_audit},ensure_ascii=False,indent=2)+'\n')
    train=np.array([i for i,r in enumerate(rows) if r['split']=='train' and not r['missing']])
    prior=json.loads((ROOT/'state/language_understanding/question_paraphrase01/results.json').read_text())
    kind_names=['purpose','reason','time','place']
    kinds=np.array([kind_names.index(row['kind']) for row in rows])
    runs=[]
    for seed in protocol['seeds']:
        rng=np.random.default_rng(seed+39000)
        base=rng.choice(train,size=(1000,32));missing=rng.integers(0,2,(1000,32));stream=base+missing
        choices=np.random.default_rng(seed+42000).integers(0,4,(1000,32))
        for arm in protocol['arms']:
            model=IntentAuxLearner(seed);opt=AdamUpdates(model.params,rate=.003)
            tag=f'{seed}_{arm}';model.save(output/(tag+'_initial.npz'))
            counts=np.zeros(len(rows),dtype=int);phrase_counts=np.zeros((len(rows),4),dtype=int);logs=[];component_logs=[]
            question_stream=hashlib.sha256()
            for step,ids in enumerate(stream,1):
                chosen=choices[step-1];batchq=pool_features[ids,chosen]
                np.add.at(phrase_counts,(ids,chosen),1)
                np.add.at(counts,ids,1);question_stream.update(batchq.astype('<f8').tobytes())
                loss,grad,parts=model.combined_grad(sf[ids],batchq,y[ids],kinds[ids],0.5 if arm=='selection_plus_intent' else 0.);opt.apply(model.params,grad)
                if step==1 or step%100==0:
                    logs.append({'step':step,'loss':loss});component_logs.append({'step':step,**parts})
            assert counts.sum()==32000 and all(not counts[i] for i,r in enumerate(rows) if r['split']!='train')
            measured={split:metrics(model,sf,qf,y,rows,split) for split in ('train','development')}
            measured['development_train_question_wording']=metrics(model,sf,tqf,y,rows,'development')
            measured['development_fresh_question_wording']=metrics(model,sf,heldq,y,rows,'development')
            reproduction=None
            if arm=='selection_only':
                old=next(r for r in prior['runs'] if r['seed']==seed and r['arm']=='varied_question')
                reproduction=all([measured==old['metrics'],counts.tolist()==old['exposures'],logs==old['losses']])
                if not reproduction:raise AssertionError('baseline reproduction failed')
            # Every fixed training phrase is measured; do not pick best wording.
            measured_pool={str(k):metrics(model,sf,pool_features[:,k],y,rows,'train') for k in range(4)}
            intent_metrics={}
            for label,queryfeatures,split in [('train',qf,'train'),('development',qf,'development'),('development_train_wording',tqf,'development'),('development_fresh_wording',heldq,'development')]:
                subset=[i for i,row in enumerate(rows) if row['split']==split and not row['missing']]
                predicted=model.intent_logp(queryfeatures[subset]).argmax(axis=1)
                intent_metrics[label]={'count':len(subset),'accuracy':float(np.mean(predicted==kinds[subset])), 'predictions':predicted.tolist(),'row_ids':subset}
            model.save(output/(tag+'_final.npz'));opt.save(output/(tag+'_adam.npz'))
            runs.append({'seed':seed,'arm':arm,'metrics':measured,'training_each_pool_wording':measured_pool,
                         'exposures':counts.tolist(),'phrase_exposures':phrase_counts.tolist(),'losses':logs,'component_losses':component_logs,
                         'sample_sha256':hashlib.sha256(stream.astype('<i8').tobytes()).hexdigest(),
                         'question_stream_sha256':question_stream.hexdigest(),'prior_baseline_exact':reproduction, 'intent_metrics':intent_metrics})
            print(seed,arm,{k:{m:v[m] for m in ['answerable_exact','false_abstention','missing_abstention','paired_both_correct']} for k,v in measured.items()},flush=True)
    paths=[Path(__file__),protocol_path,ROOT/'tools/run_question_paraphrase.py',ROOT/'brain_engine/question_intent_aux.py',ROOT/'tools/run_question_focus_abstention.py',ROOT/'tools/run_question_focus_learning.py',ROOT/'brain_engine/question_focus_learner.py',ROOT/'brain_engine/gradient_updates.py']
    result={'protocol':protocol,'runs':runs,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
