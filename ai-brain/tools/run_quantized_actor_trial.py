#!/usr/bin/env python3
"""Authored tiny ranker only: FP32/PTQ/QAT-like/ternary-from-start.

This is NOT Gemma QAT, BitNet b1.58, a language model, or an independent eval.
Gold help-trigger indices are supplied. No weights are installed.
"""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.actor_scope_trial import scope_features
from brain_engine.language_event_actor_link import candidates
from brain_engine.quant_forge import quantize_tensor_int4
from run_language_event_actor_link_trial import training_rows

SUITES={
 'exposed_dev':('actor_scope_new_family_dev_v1.json','74c84e6b2d735e3f856703f81aa228696021c8846d5f285a593b9f45e4d2e6bb'),
 'post_result_stress':('actor_scope_unseen_predicate_stress_v1.json','a1100e9bcb459bad68d27121dbd32047c3b3ce7bac39ce0ab57432cb68ad2bcc')}


def group(text,help_index):
    words=text.split()
    if type(help_index) is not int or not 0<=help_index<len(words):raise ValueError('invalid gold trigger')
    positions=candidates(words,help_index)
    if not positions:raise ValueError('no candidates')
    return np.stack([scope_features(words,p,help_index) for p in positions]),positions


def q4(weights):
    _,recovered=quantize_tensor_int4(weights.tolist())
    return np.array(recovered,dtype=np.float64)


def ternary(weights):
    scale=np.mean(np.abs(weights))
    if scale<1e-12:return np.zeros_like(weights)
    # Ternary absmean, not a BitNet implementation. STE in train below.
    return np.clip(np.round(weights/scale),-1,1)*scale


def int8_activation(x):
    # Per-row fake 8-bit activation, another controlled approximation.
    scale=np.maximum(np.max(np.abs(x),axis=1,keepdims=True)/127,1e-12)
    return np.clip(np.round(x/scale),-127,127)*scale


def train(rows,mode,steps=400,rate=1.):
    groups=[]
    for row in rows:
        x,pos=group(row['text'],row['help_index'])
        if row['actor_index'] not in pos:raise ValueError('actor label not among candidates')
        groups.append((x,pos.index(row['actor_index'])))
    weights=np.zeros(7,dtype=np.float64)
    for _ in range(steps):
        forward=q4(weights) if mode=='qat_like' else ternary(weights) if mode=='ternary_like' else weights
        gradient=np.zeros_like(weights)
        for x,target in groups:
            xx=int8_activation(x) if mode=='ternary_like' else x
            scores=xx@forward
            exp=np.exp(scores-scores.max());probs=exp/exp.sum();probs[target]-=1
            # Identity straight-through approximation; NOT derivative of quantizer.
            gradient+=xx.T@probs
        weights-=rate*gradient/len(groups)
    return weights


def load_cases(filename,sha):
    path=ROOT/'evaluation'/filename
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('case checksum changed')
    return json.loads(path.read_text())['cases']


def audit():
    rows=training_rows()
    known=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
    rows += [{'text':c['utterance'],'help_index':c['help_trigger_index'],
              'actor_index':c['gold_actor_index']} for c in known]
    models={'fp32':train(rows,'fp32'), 'qat_like':train(rows,'qat_like'),
            'ternary_like':train(rows,'ternary_like')}
    models['ptq_q4']=q4(models['fp32'])
    evaluated={'fp32':models['fp32'],'ptq_q4':models['ptq_q4'],
               'qat_like_q4':q4(models['qat_like']),
               'ternary_like_w1_58a8':ternary(models['ternary_like'])}
    result={}
    for name,(filename,sha) in SUITES.items():
        cases=load_cases(filename,sha)
        if len({c['id'] for c in cases})!=len(cases):raise ValueError('duplicate case')
        scores={}
        for method,w in evaluated.items():
            outcomes=[]
            for case in cases:
                x,positions=group(case['utterance'],case['help_trigger_index'])
                if method=='ternary_like_w1_58a8':x=int8_activation(x)
                answer=positions[int(np.argmax(x@w))]
                outcomes.append({'id':case['id'],'predicted':answer,'gold':case['gold_actor_index'],
                                 'correct':answer==case['gold_actor_index']})
            scores[method]={'answered':len(outcomes),'correct':sum(o['correct'] for o in outcomes),
                            'wrong_answered':sum(not o['correct'] for o in outcomes),
                            'rows':outcomes}
        result[name]={'total':len(cases),'suite_sha256':sha,'scores':scores}
    fp32=evaluated['fp32']
    masters={'fp32':models['fp32'],'ptq_q4':models['fp32'],
             'qat_like_q4':models['qat_like'],'ternary_like_w1_58a8':models['ternary_like']}
    return {'origin':'author_exposed_suites_not_independent','given_gold_help_trigger':True,
            'question_target_interpreted':False,'training_rows':len(rows),
            'model_installed':False,'methods':{
              key:{'weight_count':len(w),'actual_q4_packed_bytes':
                   len(quantize_tensor_int4(w.tolist())[0]) if key in ('ptq_q4','qat_like_q4') else None,
                   'fp32_weight_bytes':len(w)*4,
                   'quantization_rmse_vs_own_master':float(np.sqrt(np.mean((w-masters[key])**2)))}
              for key,w in evaluated.items()},'suites':result}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
