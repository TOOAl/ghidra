#!/usr/bin/env python3
"""Post-failure exact collision audit; no optimization or endpoint selection."""
import argparse,json
from pathlib import Path
import numpy as np
from run_record_set_pilot import ROOT,RecordSetLearner,encode,sha
from run_role_diagnostics import collisions


def set_keys(encoded):
    rx,qx,mask=encoded
    # Canonicalize only known architectural order/duplicate invariance.
    # Empty set's eventual pooled vector ignores claim, handled at learned layer.
    return [(q.tobytes(),tuple(sorted(set(r[m].reshape(int(m.sum()),-1)[j].tobytes() for j in range(int(m.sum())))))) for r,q,m in zip(rx,qx,mask)]


def collision_details(keys,labels,rows,limit=8):
    groups={}
    for i,key in enumerate(keys): groups.setdefault(key,[]).append(i)
    bad=[ids for ids in groups.values() if len(set(int(labels[i]) for i in ids))>1]
    return {**collisions(keys,labels),'conflicting_examples':[{'indices':ids,'rows':[{'premise':rows[i]['premise'],'claim':rows[i]['claim'],'label':int(labels[i])} for i in ids]} for ids in bad[:limit]]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/record_representation01');args=ap.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    source=ROOT/'state/text_weight_pilot/record_augmentation01'
    paths={'train':source/'training_variants.json','probes':source/'probes.json','new':ROOT/'state/text_weight_pilot/multi_evidence01/cases.json','old':ROOT/'state/text_weight_pilot/role_evidence01/cases.json'}
    rows=json.loads(paths['train'].read_text());audit=json.loads(paths['new'].read_text())['audit'];legacy=json.loads(paths['old'].read_text())['audit'];probe=json.loads(paths['probes'].read_text())
    datasets={'expanded_train':rows,'development':audit+legacy+probe,'joint':rows+audit+legacy+probe}
    result={'status':'post_failure_no_updates','source_hashes':{k:sha(p) for k,p in paths.items()},'runner_sha256':sha(__file__),'model_sha256':sha(ROOT/'brain_engine/record_set_learner.py'),'runs':[],'limits':['exact equality only; absence of collisions is not proof of easy learning','learned tanh saturation can create exact collisions; numeric proximity not assessed','canonical keys quotient only order and exact duplicate multiplicity','development diagnostics, not independent validation']}
    model_files=[ROOT/f'state/text_weight_pilot/record_set01/{s}_record_minmax.npz' for s in [7,11,19]]+[source/f'{s}_{a}.npz' for s in [7,11,19] for a in ['control','event_swap','one_role','combined']]
    # Raw generic encoder identical across checkpoints, audit once.
    initial=RecordSetLearner.load(model_files[0]);raw={}
    for name,data in datasets.items():
        x,y=encode(initial,data)
        raw[name]={'literal':collision_details([(r['premise'],r['claim']) for r in data],y,data),'canonical_encoded_set':collision_details(set_keys(x),y,data)}
    result['raw']=raw
    for path in model_files:
        m=RecordSetLearner.load(path);entry={'checkpoint':str(path.relative_to(ROOT)),'sha256':sha(path),'datasets':{}}
        for name,data in datasets.items():
            x,y=encode(m,data);pooled,h,p=m.forward(x)
            entry['datasets'][name]={'pooled_exact':collision_details([r.tobytes() for r in pooled],y,data),'hidden_saturated_fraction':float((np.abs(h[x[2]])>=1-1e-10).mean()),'accuracy':float((p.argmax(axis=1)==y).mean())}
        result['runs'].append(entry)
        print(path.name,{k:v['pooled_exact']['conflicting_groups'] for k,v in entry['datasets'].items()},flush=True)
    result['checkpoints_unchanged']=all(sha(ROOT/e['checkpoint'])==e['sha256'] for e in result['runs'])
    out.mkdir(parents=True);(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('raw', {k:{s:v[s]['conflicting_groups'] for s in v} for k,v in raw.items()},flush=True)


if __name__=='__main__': main()
