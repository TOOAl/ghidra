#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.gradient_updates import AdamUpdates


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probability_metrics(probabilities,targets,thresholds):
    p=np.asarray(probabilities);y=np.asarray(targets)
    if p.ndim!=2 or p.shape!=(len(y),2) or not len(y): raise ValueError('nonempty binary probabilities required')
    if not np.all(np.isfinite(p)) or np.any(p<0) or not np.allclose(p.sum(axis=1),1):
        raise ValueError('invalid probabilities')
    if not np.all(np.isin(y,[0,1])): raise ValueError('binary labels required')
    pred=p.argmax(axis=1);confidence=p.max(axis=1);correct=pred==y
    def mean_mask(mask): return float(confidence[mask].mean()) if mask.any() else None
    result={'count':len(y),'accuracy':float(correct.mean()),
        'cross_entropy':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),
        'binary_brier':float(np.square(p[:,1]-y).mean()),
        'correct_confidence':mean_mask(correct),'incorrect_confidence':mean_mask(~correct),
        'wrong_count':int((~correct).sum()),'abstention':{},'probabilities':p.tolist(),'predictions':pred.tolist()}
    for threshold in thresholds:
        if not 0.5<=threshold<=1: raise ValueError('threshold out of range')
        accept=confidence>=threshold;n=int(accept.sum())
        result['abstention'][str(threshold)]={'accepted':n,'coverage':n/len(y),
           'correct':int((correct&accept).sum()),'wrong':int((~correct&accept).sum()),
           'abstained':len(y)-n,'accuracy_accepted':float(correct[accept].mean()) if n else None}
    return result


def diagnose(model,data,thresholds):
    x,y=data;_,h,p=model.forward(x)
    result=probability_metrics(p,y,thresholds)
    result['hidden_saturation_fraction']=float((np.abs(h)>0.99).mean())
    result['both_claims_correct']=float((p.argmax(axis=1)==y).reshape(-1,2).all(axis=1).mean())
    return result


def main():
    parser=argparse.ArgumentParser(description='Fixed role-model size/learning-curve and confidence diagnostics')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_scaling01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new directory')
    pp=ROOT/'evaluation/role_scaling_protocol.json';protocol=json.loads(pp.read_text())
    cpdir=ROOT/'state/text_weight_pilot/role_interactions01'
    corpus_path=ROOT/'state/text_weight_pilot/roles01/corpus.json';corpus=json.loads(corpus_path.read_text())
    parents={seed:cpdir/f'position_cross_products_{seed}_first8_initial.npz' for seed in protocol['seeds']}
    parent_hashes={str(seed):sha(p) for seed,p in parents.items()}
    out.mkdir(parents=True)
    result={'status':'post_failure_fixed_size_and_confidence_diagnostics','protocol':protocol,'runs':[],
            'parent_hashes':parent_hashes,'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),
            'corpus_sha256':sha(corpus_path),'model_sha256':sha(ROOT/'brain_engine/role_interaction_learner.py'),
            'optimizer_sha256':sha(ROOT/'brain_engine/gradient_updates.py'),'numpy_version':np.__version__}}
    s=protocol['training'];thresholds=protocol['abstention_thresholds']
    for seed in protocol['seeds']:
        for size in protocol['fit_sizes']:
            model=RoleInteractionLearner.load(parents[seed])
            data={k:(model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])) for k,rows in corpus.items()}
            fit=tuple(v[:size] for v in data['train'])
            opt=AdamUpdates(model.params,**{k:v for k,v in s.items() if k in ['rate','beta1','beta2','epsilon']})
            stages=[]
            for step in range(s['steps']+1):
                if step in protocol['measurement_steps']:
                    _,g=model.gradients(*fit)
                    stages.append({'step':step,'fit':diagnose(model,fit,thresholds),
                      'train':diagnose(model,data['train'],thresholds),'audit':diagnose(model,data['audit'],thresholds),
                      'fit_gradient_l2':float(sum(np.square(v).sum() for v in g.values())**0.5)})
                if step==s['steps']: break
                ids=model.rng.integers(0,len(fit[1]),s['batch'])
                _,g=model.gradients(fit[0][ids],fit[1][ids]);opt.apply(model.params,g);model.updates+=1
            stem=f'seed{seed}_size{size}'
            path=out/(stem+'.npz');model.save(path);opt.save(out/(stem+'_optimizer.npz'))
            result['runs'].append({'seed':seed,'fit_size':size,'sampled_targets':s['steps']*s['batch'],
                 'expected_draws_per_example':s['steps']*s['batch']/size,
                 'stages':stages,'checkpoint':path.name,'sha256':sha(path)})
            final=stages[-1]
            print(seed,size,'fit',round(final['fit']['accuracy'],4),'audit',round(final['audit']['accuracy'],4),
                  'audit_CE',round(final['audit']['cross_entropy'],5),
                  'wrong_conf',final['audit']['incorrect_confidence'],flush=True)
    result['parents_unchanged']=all(sha(p)==parent_hashes[str(seed)] for seed,p in parents.items())
    if not result['parents_unchanged']: raise RuntimeError('parent changed')
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
