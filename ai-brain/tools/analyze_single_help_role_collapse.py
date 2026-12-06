#!/usr/bin/env python3
"""Saved-output audit and untrained head sensitivity probe, no updates."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.single_help_model import SingleHelpModel
OUTPUT=ROOT/'state/language_understanding/single_help_role_diagnostic01'
RUN=ROOT/'state/language_understanding/single_help_trial_run01/result.json'


def softmax(values):
    shifted=values-values.max();p=np.exp(shifted);return p/p.sum()


def linearized_span_distribution(model,cache):
    # Controlled head intervention, not a change to the model's parameters.
    hidden=cache['joined']@model.params['head_w']+model.params['head_bias']
    logits=hidden@model.params['head_out']+model.params['head_out_bias']
    return softmax(np.array([logits[i,0]+logits[j,1] for i,j in cache['pairs']]))


def cosine(a,b,keys):
    dot=sum(float(np.sum(a[k]*b[k])) for k in keys)
    aa=sum(float(np.sum(a[k]**2)) for k in keys);bb=sum(float(np.sum(b[k]**2)) for k in keys)
    return None if aa==0 or bb==0 else dot/(aa*bb)**.5


def probe(model,case):
    text=case['text'];ha,hc=model.forward(text,model.helper_question);ra,rc=model.forward(text,model.recipient_question)
    hp=softmax(ha[:-1]);rp=softmax(ra[:-1])
    lh=linearized_span_distribution(model,hc);lr=linearized_span_distribution(model,rc)
    _,hg=model.loss_grad(text,model.helper_question,case['helper'])
    _,rg=model.loss_grad(text,model.recipient_question,case['recipient'])
    hi=hc['pairs'].index(tuple(case['helper']));ri=hc['pairs'].index(tuple(case['recipient']))
    return {'case_id':case['case_id'],
            'question_vector_l2':float(np.linalg.norm(hc['q']-rc['q'])),
            'actual_full_distribution_tv':float(.5*np.abs(np.exp(ha)-np.exp(ra)).sum()),
            'actual_nonnull_span_distribution_tv':float(.5*np.abs(hp-rp).sum()),
            'linearized_nonnull_span_distribution_tv':float(.5*np.abs(lh-lr).sum()),
            'actual_argmax_equal':bool(ha.argmax()==ra.argmax()),
            'helper_query_helper_minus_recipient_logp':float(ha[hi]-ha[ri]),
            'recipient_query_helper_minus_recipient_logp':float(ra[hi]-ra[ri]),
            'role_head_gradient_cosine':cosine(hg,rg,[k for k in hg if k.startswith('head_')]),
            'encoder_gradient_cosine':cosine(hg,rg,[k for k in hg if k=='embedding' or k.startswith(('f_','b_'))])}


def main():
    result=json.loads(RUN.read_text());data=ROOT/result['config']['dataset'];cases=json.loads(data.read_text())
    for name,sha in result['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('historical source mismatch: '+name)
    saved=[]
    for c in result['conditions']:
        for stage in ['before','after']:
            for split in ['train','development']:
                predictions=c[stage][split]['predictions']
                saved.append({'condition':c['condition'],'stage':stage,'split':split,'total':len(predictions),
                              'identical_role_spans':sum(p['helper']==p['recipient'] for p in predictions),
                              'scope':'saved argmax only; no probability or trained-weight inspection'})
    model=SingleHelpModel(seed=7);before={k:v.copy() for k,v in model.params.items()}
    measurements=[probe(model,c) for c in cases if c['split']=='train']
    if not all(np.array_equal(before[k],v) for k,v in model.params.items()):raise AssertionError('parameters changed')
    report={'status':'hypothesis_diagnostic_not_causal_explanation_or_learning_result',
            'saved_prediction_audit':saved,'fresh_initialization_probe':measurements,
            'summary':{'initial_argmax_equal_train':sum(row['actual_argmax_equal'] for row in measurements),
                       'train_texts':len(measurements),
                       'actual_nonnull_tv_median':float(np.median([row['actual_nonnull_span_distribution_tv'] for row in measurements])),
                       'linearized_nonnull_tv_max':max(row['linearized_nonnull_span_distribution_tv'] for row in measurements)},
            'parameters_unchanged':True,'optimizer_updates':0,'new_training_runs':0,
            'limitations':['Trained weights were not retained; probe only measures fresh initialization.',
                          'Linearized head removes tanh only in a diagnostic computation; it is not the actual trained model.',
                          'Negative gradient cosine is local first-order opposition, not proof of harmful learning dynamics.',
                          'No claim of semantic independence, general understanding or single-cause explanation.'],
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             [Path(__file__),RUN,data,ROOT/'brain_engine/single_help_model.py',ROOT/'brain_engine/h1a_span.py']}}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'observations.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'summary':report['summary'],'saved_prediction_audit':saved},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
