#!/usr/bin/env python3
"""Reproduce authored trial cases; never infer copyright or independent labels."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_single_help_trial_v2 import build_cases


def audit(root=ROOT):
    data=root/'state/language_understanding/single_help_trial02'
    path=data/'cases.json'
    source=root/'tools/prepare_single_help_trial_v2.py'
    manifest=json.loads((data/'manifest.json').read_text())
    stored=json.loads(path.read_text())
    source_ok=hashlib.sha256(source.read_bytes()).hexdigest()==manifest['generator_sha256']
    data_ok=hashlib.sha256(path.read_bytes()).hexdigest()==manifest['cases_sha256']
    reproducible=stored==build_cases()
    labels={c['review_status'] for c in stored}
    return {'generator_sha256_matches':source_ok,'cases_sha256_matches':data_ok,
            'generator_output_matches_parsed_cases':reproducible,
            'total':len(stored),'label_review_statuses':sorted(labels),
            'third_party_material_rights_verified':False,
            'independent_label_review_verified':False,
            'unexposed_evaluation_verified':False,
            'promotion_evidence_sufficient':False}


if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False,indent=2))
