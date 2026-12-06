#!/usr/bin/env python3
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from run_record_auxiliary import ROOT,fresh,RecordSetLearner,AdamUpdates,encode,take,sha,draw,breakdown
from run_record_single_focus import single_confusion
from brain_engine.evidence_axis_learner import EvidenceAxisLearner,BITS


def metrics(model,rows,data):
    result=model.measure(*data);p=np.array(result['probabilities']);y=data[1];pred=np.array(result['predictions']);bit=p@BITS
    result['bit_bce_sum']=float(-(BITS[y]*np.log(np.maximum(bit,1e-300))+(1-BITS[y])*np.log(np.maximum(1-bit,1e-300))).sum(axis=1).mean())
    result['false_support_count']=int(((y!=0)&(pred==0)).sum());result['non_supported_count']=int((y!=0).sum())
    result['single']=single_confusion(rows,result);result['breakdown']=breakdown(rows,result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/evidence_axes01');args=ap.parse_args();out=args.output
    if out.exists():raise SystemExit('Output exists')
    pp=ROOT/'evaluation/evidence_axis_protocol.json';protocol=json.loads(pp.read_text());cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';cases=json.loads(cp.read_text());vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
    result={'protocol':protocol,'runs':[],'provenance':{'protocol':sha(pp),'runner':sha(__file__),'cases':sha(cp),'model':sha(ROOT/'brain_engine/evidence_axis_learner.py'),'shared_model':sha(ROOT/'brain_engine/record_set_learner.py'),'optimizer':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy':np.__version__}}
    out.mkdir(parents=True)
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            model=EvidenceAxisLearner(RecordSetLearner(fresh(vocab,seed)),arm);train=encode(model,cases['train']);dev=encode(model,cases['development'])
            initial_uniform=bool(np.all(model.forward(dev[0])[2]==0.25));assert initial_uniform
            model.save(out/f'{seed}_{arm}_initial.npz');before={'train':metrics(model,cases['train'],train),'development':metrics(model,cases['development'],dev)}
            rng=np.random.default_rng(seed+12700);counts=np.zeros(len(train[1]),dtype=int);digest=hashlib.sha256();opt=AdamUpdates(model.params,rate=protocol['rate']);logs=[]
            for step in range(1,protocol['steps']+1):
                ids=draw(rng,train[1]);np.add.at(counts,ids,1);digest.update(ids.tobytes());loss,g=model.gradients(take(train[0],ids),train[1][ids])
                if step==1 or step%100==0:logs.append({'step':step,'sampled_objective_loss':loss,'gradient_norm':float(np.sqrt(sum(np.sum(v*v) for v in g.values())))})
                opt.apply(model.params,g);model.updates+=1
            path=out/f'{seed}_{arm}.npz';model.save(path);opt.save(out/f'{seed}_{arm}_optimizer.npz');after={'train':metrics(model,cases['train'],train),'development':metrics(model,cases['development'],dev)}
            result['runs'].append({'seed':seed,'arm':arm,'before':before,'after':after,'parameters':sum(v.size for v in model.params.values()),'initial_uniform':initial_uniform,'sample_schedule_sha256':digest.hexdigest(),'exposures_per_train_row':counts.tolist(),'class_exposures':[int(counts[train[1]==c].sum()) for c in range(4)],'updates':model.updates,'adam_step':opt.step,'training_log':logs,'checkpoint_sha256':sha(path)})
            print(seed,arm,'train',round(after['train']['accuracy'],4),'dev',round(after['development']['accuracy'],4),'jointCE',round(after['development']['cross_entropy'],4),'false_support',after['development']['false_support_count'],'single_fc',after['development']['single']['false_conflict_fraction'],flush=True)
    for seed in protocol['seeds']:assert len({r['sample_schedule_sha256'] for r in result['runs'] if r['seed']==seed})==1
    result['cases_unchanged']=sha(cp)==result['provenance']['cases'];assert result['cases_unchanged']
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
