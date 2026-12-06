#!/usr/bin/env python3
"""Literature-motivated frozen-checkpoint diagnostic; never applies updates."""
import argparse,json
from pathlib import Path
import numpy as np
from run_record_auxiliary import ROOT,RecordSetLearner,encode,take,sha,draw


def geometry(a,b,keys):
    dot=sum(float(np.sum(a[k]*b[k])) for k in keys)
    na=float(np.sqrt(sum(float(np.sum(a[k]**2)) for k in keys)))
    nb=float(np.sqrt(sum(float(np.sum(b[k]**2)) for k in keys)))
    return {'dot':dot,'main_norm':na,'aux_norm':nb,'cosine':float(np.clip(dot/(na*nb),-1,1)) if na>0 and nb>0 else None,'aux_to_main_norm':nb/na if na>0 else None}


def summarize(rows):
    valid=[r['cosine'] for r in rows if r['cosine'] is not None]
    ratios=[r['aux_to_main_norm'] for r in rows if r['aux_to_main_norm'] is not None]
    return {'batches':len(rows),'valid_cosine_batches':len(valid),'negative_cosine_batches':sum(c<0 for c in valid),'mean_cosine':float(np.mean(valid)) if valid else None,'median_aux_to_main_norm':float(np.median(ratios)) if ratios else None}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/auxiliary_gradients01');args=ap.parse_args();out=args.output
    if out.exists():raise SystemExit('Output exists')
    cp=ROOT/'state/text_weight_pilot/record_pair_split01/cases.json';axp=ROOT/'state/text_weight_pilot/record_auxiliary01/auxiliary_cases.json';train=json.loads(cp.read_text())['train'];aux=json.loads(axp.read_text());second=aux+[r for r in train if r['label']==3]
    source=axp.parent;result={'status':'post_failure_frozen_diagnostic_no_updates','sampling':'32 frozen batches per checkpoint; each stream16/class; same sample indices within seed at each checkpoint; actual mixed auxiliary stream includes main conflicts','sources':{str(p.relative_to(ROOT)):sha(p) for p in [cp,axp]},'runner_sha256':sha(__file__),'runs':[],'limits':['not training trajectory','negative cosine is not proof of negative generalization transfer','curvature and actual Adam-preconditioned steps not measured','no PCGrad,MGDA,Bloop or task-specific head implemented']}
    for seed in [7,11,19]:
        for name in ['main_twice_initial','main_twice','record_auxiliary']:
            p=source/f'{seed}_{name}.npz';m=RecordSetLearner.load(p);x,y=encode(m,train);a,z=encode(m,second);rng=np.random.default_rng(seed+10700);rng2=np.random.default_rng(seed+11700);groups={'all':list(m.params),'encoder':['embedding','w','b'],'head':['out','bias']};batches={k:[] for k in groups};before=sha(p);weights={k:v.copy() for k,v in m.params.items()}
            for _ in range(32):
                ids=draw(rng,y);jds=draw(rng2,z);_,g=m.gradients(take(x,ids),y[ids]);_,h=m.gradients(take(a,jds),z[jds])
                for k,keys in groups.items():batches[k].append(geometry(g,h,keys))
            if any(not np.array_equal(v,m.params[k]) for k,v in weights.items()) or sha(p)!=before:raise RuntimeError('diagnostic mutated model')
            entry={'seed':seed,'checkpoint':str(p.relative_to(ROOT)),'sha256':before,'summary':{k:summarize(v) for k,v in batches.items()},'batches':batches};result['runs'].append(entry);print(seed,name,entry['summary'],flush=True)
    out.mkdir(parents=True);(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
