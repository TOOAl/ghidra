#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json
from pathlib import Path
from run_role_pair_learning import ROOT,sha,RoleInteractionLearner,diagnose,np


def transform_rows(rows,kind):
    result=[]
    for row in rows:
        new=dict(row)
        if kind=='reverse_record_field_order':
            sender,recipient=row['record_group'].split('->')
            new['premise']=f'수신자: {recipient}; 발신자: {sender}.'
        elif kind=='extra_spaces_in_record_and_claim':
            for key in ['premise','claim']:
                new[key]=row[key].replace(':',': ').replace(';','; ').replace(' ', '  ')
        else: raise ValueError('unknown transform')
        result.append(new)
    return result


def main():
    parser=argparse.ArgumentParser(description='Post-success surface stress, no training')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/role_pairs_stress01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists')
    pp=ROOT/'evaluation/role_pair_stress_protocol.json';protocol=json.loads(pp.read_text())
    source=ROOT/'state/text_weight_pilot/role_pairs01'
    old=json.loads((source/'results.json').read_text())
    corpus=ROOT/'state/text_weight_pilot/roles01/corpus.json'
    rows=json.loads(corpus.read_text())['audit']
    sets={'original':rows,**{kind:transform_rows(rows,kind) for kind in protocol['transforms']}}
    out.mkdir(parents=True)
    result={'protocol':protocol,'training_updates':0,'runs':[],'provenance':{'runner_sha256':sha(__file__),
        'protocol_sha256':sha(pp),'source_results_sha256':sha(source/'results.json'),'corpus_sha256':sha(corpus)}}
    for record in old['runs']:
        path=source/record['checkpoint'];before=sha(path);model=RoleInteractionLearner.load(path)
        metrics={}
        for kind,examples in sets.items():
            pairs=[(r['premise'],r['claim']) for r in examples]
            metrics[kind]=diagnose(model,(model.encode(pairs),np.array([r['label'] for r in examples])),[.9])
        if sha(path)!=before: raise RuntimeError('checkpoint changed')
        result['runs'].append({'seed':record['seed'],'arm':record['arm'],'checkpoint_sha256':before,'metrics':metrics})
        print(record['seed'],record['arm'],{k:round(v['accuracy'],4) for k,v in metrics.items()})
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (out/'cases.json').write_text(json.dumps(sets,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
