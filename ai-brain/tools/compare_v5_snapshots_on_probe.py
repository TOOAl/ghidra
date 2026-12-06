#!/usr/bin/env python3
"""Read-only comparison of two already-trained V5 arms on an exposed author probe."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.help_inference_snapshot import load_snapshot
from brain_engine.transfer_audit import audit_transfer


def compare(root=ROOT, manifest_name='v5_new_sentence_probe_20261108.json'):
    if manifest_name not in ('v5_new_sentence_probe_20261108.json',
                             'language_forge_counterfactual_dev_20261108.json'):
        raise ValueError('unsupported authored manifest')
    case_path=root/'evaluation'/manifest_name
    cases=json.loads(case_path.read_text())['cases']
    base=root/'state/language_understanding/help_role_token_v5_run01'
    training_path=root/'state/language_understanding/single_help_trial02/cases.json'
    report=json.loads((base/'result.json').read_text())
    digest=hashlib.sha256(training_path.read_bytes()).hexdigest()
    if report['source_sha256']['state/language_understanding/single_help_trial02/cases.json']!=digest:
        raise ValueError('training data differs from recorded report')
    train=[{'id':c['case_id'],'text':c['text'],'family':c['family_id']}
           for c in json.loads(training_path.read_text()) if c['split']=='train']
    rows=[{'id':c['id'],'text':c['text'],'family':c['family'],
           'gold':json.dumps([c['helper'],c['recipient'],c['state']],ensure_ascii=False)} for c in cases]
    arms={}
    for name in ('V5-Role','V5-Joint'):
        condition=next(x for x in report['conditions'] if x['id']==name)
        path=base/(name+'_final.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=condition['snapshots']['final']['sha256']:
            raise ValueError('checkpoint hash differs from recorded report')
        model,meta=load_snapshot(path)
        if meta['provenance'].get('dataset_sha256')!=digest or meta['provenance'].get('updates')!=condition['training']['updates_completed']:
            raise ValueError('training provenance mismatch')
        predictions=[]
        for c in cases:
            p=model.predict_components(c['text'])
            predictions.append({'id':c['id'], 'helper':p['helper']['quote'],
                                'recipient':p['recipient']['quote'], 'state':p['clause_state']})
        audit=audit_transfer(train,rows,[{'id':p['id'], 'answer':json.dumps([p['helper'],p['recipient'],p['state']],ensure_ascii=False)
                                           if p['helper'] is not None and p['recipient'] is not None else None}
                                          for p in predictions])
        arms[name]={'updates':condition['training']['updates_completed'],
                    'exposures':condition['training']['training_text_exposures'],
                    'null_role_outputs':sum(p['helper'] is None or p['recipient'] is None for p in predictions),
                    'null_is_calibrated_abstention':False,
                    'predictions':predictions,'strict_author_label_audit':audit}
    return {'manifest_sha256':hashlib.sha256(case_path.read_bytes()).hexdigest(),
            'arms':arms,'already_observed_author_probe':True,
            'independent_evaluation_proven':False,'promotion_eligible':False}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='v5_new_sentence_probe_20261108.json',
                        choices=('v5_new_sentence_probe_20261108.json',
                                 'language_forge_counterfactual_dev_20261108.json'))
    args=parser.parse_args()
    print(json.dumps(compare(manifest_name=args.manifest),ensure_ascii=False,indent=2))
