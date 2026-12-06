#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys
import json
import hashlib
import argparse
import itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.role_text_learner import RoleTextLearner
from brain_engine.tiny_text_model import TinyTextModel


def make_data(protocol):
    config=protocol['data'];sets={'train':[],'audit':[]}
    for index,(a,b) in enumerate(itertools.combinations(config['names'],2)):
        split='audit' if index%4==0 else 'train'
        for sender,recipient in ((a,b),(b,a)):
            premise=config['premise'].format(sender=sender,recipient=recipient)
            for role,correct,other in [('발신자',sender,recipient),('수신자',recipient,sender)]:
                for name,label in [(correct,1),(other,0)]:
                    sets[split].append({'record_group':f'{sender}->{recipient}','premise':premise,
                                        'claim':config['claim'].format(role=role,name=name),'label':label})
    return sets


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description='Actual weight training on raw-character record/claim pairs, not general NLI.')
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/roles01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; use a new directory')
    pp=ROOT/'evaluation/role_text_protocol.json';protocol=json.loads(pp.read_text())
    sets=make_data(protocol)
    vocab=['<UNK>']+sorted(set(''.join(r[k] for r in sets['train'] for k in ['premise','claim'])))
    parent_path=ROOT/'state/text_weight_pilot/run01/step400_resumed.npz'
    parent=TinyTextModel.load(parent_path)
    parent_vectors={c:parent.params['embedding'][i].copy() for i,c in enumerate(parent.vocabulary) if c in vocab and c!='<UNK>'}
    out.mkdir(parents=True)
    (out/'corpus.json').write_text(json.dumps(sets,ensure_ascii=False,indent=2)+'\n')
    result={'status':'executed_raw_character_record_consistency_training','protocol':protocol,
            'data_counts':{k:len(v) for k,v in sets.items()},'baseline_accuracy':0.5,
            'copied_parent_character_embeddings':len(parent_vectors),'arms':{},
            'provenance':{'protocol_sha256':sha(pp),'runner_sha256':sha(__file__),
                          'module_sha256':sha(ROOT/'brain_engine/role_text_learner.py'),
                          'parent_checkpoint_sha256':sha(parent_path),'corpus_sha256':sha(out/'corpus.json'),
                          'numpy_version':np.__version__},
            'deployed_core_changed':False,'exam_material_used':False}
    cfg=protocol['models'];schedule=protocol['training']
    for arm in cfg['arms']:
        model=RoleTextLearner(vocab,cfg['bins'][arm],cfg['embedding'],cfg['hidden'],cfg['seed'],parent_vectors)
        encoded={k:(model.encode([(r['premise'],r['claim']) for r in rows]),np.array([r['label'] for r in rows])) for k,rows in sets.items()}
        model.save(out/(arm+'_initial.npz'))
        before={k:model.measure(*v) for k,v in encoded.items()}
        initial_params={k:v.copy() for k,v in model.params.items()}
        model.train(*encoded['train'],steps=schedule['steps'],batch=schedule['batch'],rate=schedule['learning_rate'])
        path=out/(arm+'_trained.npz');model.save(path)
        after={k:model.measure(*v) for k,v in encoded.items()}
        reload=RoleTextLearner.load(path)
        unknown={k:sum(model.lookup.get(c,0)==0 for r in rows for field in ['premise','claim'] for c in r[field]) for k,rows in sets.items()}
        result['arms'][arm]={'parameter_count':sum(v.size for v in model.params.values()),
                            'before':before,'after':after,'updates':model.updates,'sha256':sha(path),
                            'unknown_input_character_count':unknown,
                            'changed_parameters':sum(int((model.params[k]!=initial_params[k]).sum()) for k in model.params),
                            'reload_predictions_exact':all(np.array_equal(model.forward(v[0])[2],reload.forward(v[0])[2]) for v in encoded.values())}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('Examples:',result['data_counts'],'copied character vectors:',len(parent_vectors))
    for arm,row in result['arms'].items():
        print(arm)
        for stage in ('before','after'):
            print(stage,json.dumps({k:{metric:v[metric] for metric in ['loss','accuracy','both_claims_correct_in_role_swap_pairs']} for k,v in row[stage].items()}))


if __name__=='__main__': main()
