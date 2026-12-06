#!/usr/bin/env python3
"""Read-only audit of fixed authored negation cases against saved development models."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_situation_pointer import TokenEvidenceStudent
from run_language_situation_pointer_dev import score, SOURCE_SHA

SUITE_SHA='c2fde90f0f664a6833e762df35cff0e18e014943b7300b48582c461961ede2f0'


def audit():
    suite=ROOT/'evaluation/language_negation_scope_dev_v1.json'
    source_path=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    pointer_path=ROOT/'state/language_understanding/principle_trials/pointer_seed7_v1/pointer.npz'
    for path,expected in ((suite,SUITE_SHA),(source_path,SOURCE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('fixed audit input changed: '+str(path))
    cases=json.loads(suite.read_text())['cases']
    if len(cases)!=10 or len({c['id'] for c in cases})!=10:
        raise ValueError('suite inventory changed')
    source=SituationSlotStudent.load_development(source_path)
    pointer=TokenEvidenceStudent.load_development(pointer_path,source)
    return {'suite_sha256':SUITE_SHA,'origin':'authored_development_not_independent',
            'model_installed':False,'source':score(cases,source.predict),
            'pointer':score(cases,pointer.predict)}


if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False,indent=2))
