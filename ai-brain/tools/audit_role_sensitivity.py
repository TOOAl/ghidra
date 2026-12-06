#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,json,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_interaction_learner import RoleInteractionLearner
from stress_role_pair_learning import transform_rows


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def swap_values(rows):
    result=[]
    for r in rows:
        sender,recipient=r['record_group'].split('->')
        result.append(dict(r,record_group=f'{recipient}->{sender}',
                           premise=f'발신자: {recipient}; 수신자: {sender}.',label=1-r['label']))
    return result


def compare(prediction,variant,target,flipped=False):
    a=np.asarray(prediction);b=np.asarray(variant);y=np.asarray(target)
    if a.shape!=b.shape or a.shape!=y.shape or not len(y): raise ValueError('aligned nonempty cases required')
    expected=1-y if flipped else y
    return {'variant_accuracy':float((b==expected).mean()),
            'both_correct':float(((a==y)&(b==expected)).mean()),
            'prediction_changed_fraction':float((a!=b).mean()),
            'prediction_agreement_fraction':float((a==b).mean())}


def probabilities(model,rows):
    return model.forward(model.encode([(r['premise'],r['claim']) for r in rows]))[2]


def collisions():
    pairs=[{'kind':'authored_English_scope_example','first':'He is now here.','second':'He is nowhere.',
            'distinction':'presence here now versus not locatable; not a frequency claim or a model comprehension result'},
           {'kind':'exact_identifier_example','first':'가 람','second':'가람',
            'distinction':'different exact identifier strings; not a claim that all Korean names require internal spaces'}]
    for p in pairs:
        p['same_original']=p['first']==p['second']
        p['same_after_whitespace_deletion']=''.join(p['first'].split())==''.join(p['second'].split())
    return pairs


def main():
    parser=argparse.ArgumentParser(description='No-training role sensitivity and unsupported-input audit')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_sensitivity01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_sensitivity_protocol.json';protocol=json.loads(pp.read_text())
    source=ROOT/'state/text_weight_pilot/role_invariance01'
    parents=json.loads((source/'results.json').read_text())
    corpus_path=ROOT/'state/text_weight_pilot/roles01/corpus.json'
    rows=json.loads(corpus_path.read_text())['audit'];y=np.array([r['label'] for r in rows])
    changed={'field_order':transform_rows(rows,'reverse_record_field_order'),
             'swap_values':swap_values(rows),'no_record':[dict(r,premise='',label=None) for r in rows]}
    out.mkdir(parents=True)
    result={'status':'development_sensitivity_audit_no_training','protocol':protocol,'runs':[],
      'whitespace_collision_examples':collisions(),
      'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),'corpus_sha256':sha(corpus_path),
                    'parent_results_sha256':sha(source/'results.json'),
                    'model_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
                    'transform_sha256':sha(ROOT/'tools/stress_role_pair_learning.py'),'numpy_version':np.__version__}}
    for run in parents['runs']:
        path=source/run['checkpoint'];before=sha(path);model=RoleInteractionLearner.load(path)
        original=probabilities(model,rows);pred=original.argmax(axis=1)
        order=probabilities(model,changed['field_order']);swap=probabilities(model,changed['swap_values'])
        empty=probabilities(model,changed['no_record']);confidence=empty.max(axis=1)
        unique_ids=list({(r['premise'],r['claim']):i for i,r in enumerate(changed['no_record'])}.values())
        no_record={'unique_input_count':len(unique_ids),
                   'unique_accepted_at_0_9':int((confidence[unique_ids]>=.9).sum()),
                   'expected_status':'unknown_no_record_evidence','trained_unknown_output_exists':False,
                   'count':len(rows),'max_output_mean':float(confidence.mean()),
                   'max_output_min':float(confidence.min()),'max_output_max':float(confidence.max()),
                   'accepted_at_0_9':int((confidence>=.9).sum()),'abstained_at_0_9':int((confidence<.9).sum()),
                   'probabilities':empty.tolist(),'forced_binary_predictions':empty.argmax(axis=1).tolist(),
                   'binary_accuracy':None}
        row={'seed':run['seed'],'arm':run['arm'],'checkpoint_sha256':before,
             'original_accuracy':float((pred==y).mean()),
             'field_order':compare(pred,order.argmax(axis=1),y),
             'swap_values':compare(pred,swap.argmax(axis=1),y,True),'no_record':no_record,
             'original_probabilities':original.tolist(),'order_probabilities':order.tolist(),'swapped_probabilities':swap.tolist()}
        result['runs'].append(row)
        if sha(path)!=before: raise RuntimeError('checkpoint modified')
        print(run['seed'],run['arm'],'order_both',round(row['field_order']['both_correct'],4),
              'swap_both',round(row['swap_values']['both_correct'],4),'empty_accept90',no_record['accepted_at_0_9'],flush=True)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (out/'cases.json').write_text(json.dumps({'original':rows,**changed},ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
