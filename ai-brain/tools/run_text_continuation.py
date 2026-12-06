#!/usr/bin/env python3
"""Paired tiny character-weight continuation experiment; not exam reasoning."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.tiny_text_model import TinyTextModel

NEW_TRAIN=[
 '서로 다른 계약의 당사자를 같은 사람으로 바꾸지 않는다.',
 '어떤 권리를 포기했다는 말은 모든 권리를 포기했다는 뜻이 아니다.',
 '조건이 달라졌으면 이전 결론을 그대로 적용하지 않는다.',
 '값의 변화와 나중의 값은 서로 다르다.',
 '일어난 일을 설명하는 문장과 해야 할 일을 설명하는 문장은 다르다.',
 '같은 시간에 멈춘 두 동작이 같은 이유로 멈췄다고 확정하지 않는다.',
 '일부 조건에서의 결과를 다른 모든 조건의 결과로 바꾸지 않는다.',
 'The parties to one contract are not always the parties to another contract.',
 'Giving up one right does not mean giving up every right.',
 'A change in a value is not the final value.',
 'Stopping at the same time does not prove the same cause.',
 'A claim about an event does not by itself permit that event.'
]
NEW_AUDIT=[
 '한 계약의 대가를 다른 계약의 대가로 옮겨 판단하지 않는다.',
 '일부 권리의 포기가 모든 권리의 포기라는 결론은 아니다.',
 '동작이 멈춘 시간만으로 그 이유를 확정하지 않는다.',
 'A possible change is not a certain change.',
 'A claim does not by itself prove a cause.',
 'Giving up a right is not giving up all rights.'
]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay_batch(rng,old,new,batch):
    if batch<=0 or batch%2: raise ValueError('balanced replay needs a positive even batch')
    oi=rng.integers(0,len(old[1]),batch//2)
    ni=rng.integers(0,len(new[1]),batch//2)
    return np.concatenate([old[0][oi],new[0][ni]]),np.concatenate([old[1][oi],new[1][ni]])


def mixed_train(model,old,new,steps,batch,rate):
    for _ in range(steps):
        x,y=replay_batch(model.rng,old,new,batch)
        _,grads=model.gradients(x,y)
        for key in model.params: model.params[key]-=rate*grads[key]
        model.updates+=1


def measure(model,data):
    result=model.evaluate(*data)
    x,y=data;known=y!=0
    result['known_target_characters']=int(known.sum())
    result['known_target_cross_entropy']=model.evaluate(x[known],y[known])['mean_cross_entropy'] if known.any() else None
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-dir',type=Path,default=ROOT/'state/text_weight_pilot/run01')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/continuation01')
    args=parser.parse_args()
    out=args.output
    if out.exists(): raise SystemExit('Output exists; use a new directory, never overwrite checkpoints')
    pp=ROOT/'evaluation/text_continuation_protocol.json'
    protocol=json.loads(pp.read_text());train_config=protocol['training']
    checkpoint=args.parent_dir/'step400_resumed.npz'
    before_hash=sha(checkpoint)
    parent=TinyTextModel.load(checkpoint)
    old=json.loads((args.parent_dir/'corpus.json').read_text())
    sets={'old_train':old['train'],'old_audit':old['audit'],'new_train':NEW_TRAIN,'new_audit':NEW_AUDIT}
    all_train=set(old['train']+NEW_TRAIN)
    if all_train.intersection(old['audit']+NEW_AUDIT): raise ValueError('exact train/audit sentence overlap')
    encoded={key:parent.examples(value) for key,value in sets.items()}
    initial={key:measure(parent,data) for key,data in encoded.items()}
    out.mkdir(parents=True)
    (out/'corpus.json').write_text(json.dumps({'author_kind':'assistant_newly_authored_development_data','sets':sets,
        'limits':'Shared concepts and substrings, not independent evaluation; no explicit error labels or corrected counterexamples'},ensure_ascii=False,indent=2)+'\n')
    arms={}
    for name in protocol['arms']:
        model=TinyTextModel.load(checkpoint)
        steps=train_config['steps_per_arm'];batch=train_config['batch'];rate=train_config['learning_rate']
        if name=='half_old_half_new':
            mixed_train(model,encoded['old_train'],encoded['new_train'],steps,batch,rate)
            old_samples=new_samples=steps*batch//2
        else:
            key='old_train' if name=='old_only' else 'new_train'
            model.train(*encoded[key],steps=steps,batch=batch,rate=rate)
            old_samples=steps*batch if name=='old_only' else 0
            new_samples=steps*batch if name=='new_only' else 0
        path=out/(name+'.npz');model.save(path)
        metrics={key:measure(model,data) for key,data in encoded.items()}
        deltas={key:{metric:values[metric]-initial[key][metric] for metric in
                     ['mean_cross_entropy','next_character_accuracy','known_target_cross_entropy']}
                for key,values in metrics.items()}
        arms[name]={'checkpoint':path.name,'sha256':sha(path),'total_updates':model.updates,
                    'added_updates':steps,'sampled_old_targets':old_samples,'sampled_new_targets':new_samples,
                    'metrics':metrics,'deltas_from_parent':deltas}
    if sha(checkpoint)!=before_hash: raise RuntimeError('parent checkpoint was modified')
    result={'status':'executed_matched_budget_character_continuation','protocol':protocol,
            'parent_checkpoint_sha256':before_hash,'parent_unchanged':True,'parent_metrics':initial,'arms':arms,
            'provenance':{'runner_sha256':sha(__file__),'protocol_sha256':sha(pp),
                          'module_sha256':sha(ROOT/'brain_engine/tiny_text_model.py'),
                          'corpus_sha256':sha(out/'corpus.json'),'parent_corpus_sha256':sha(args.parent_dir/'corpus.json'),
                          'numpy_version':np.__version__},
            'limits':['One seed, one order, authored tiny datasets; not statistically independent generalization',
                      'Frozen vocabulary with UNK; even known-target loss can use UNK in its context',
                      'Equal compute budgets, not equal new-data or old-data exposure across arms',
                      'Training text distribution is not semantic error correction',
                      'No exam originals/answers/solution text; no deployed core replacement']}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('Parent:',json.dumps({k:round(v['mean_cross_entropy'],5) for k,v in initial.items()}))
    for arm,row in arms.items():
        print(arm,json.dumps({k:round(v['mean_cross_entropy'],5) for k,v in row['metrics'].items()}))
    print('Full results:',out/'results.json')


if __name__=='__main__': main()
