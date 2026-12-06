#!/usr/bin/env python3
"""Author adversarial audit: do not edit the frozen cases after inspection."""
import hashlib
import json
from run_language_negation_scope_trial import ROOT, rows, SOURCE_SHA
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from run_language_situation_pointer_dev import score
from brain_engine.language_context_safety_gate import guarded_predict

SHA='f69f230f02e7b7e6cb70483a3ee895449f073bf26392880a73fe67c7467c27d1'


def audit():
    path=ROOT/'evaluation/language_negation_stress_dev_v1.json'
    source_path=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(source_path.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen evaluation or source mismatch')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=12 or len({r['id'] for r in cases})!=12:
        raise ValueError('stress inventory mismatch')
    source=SituationSlotStudent.load_development(source_path)
    candidate=RightNeighborEvidenceStudent(source,True)
    candidate.fit(rows())
    return {'origin':'post_trial_author_stress_not_independent','suite_sha256':SHA,
            'model_installed':False,'candidate':score(cases,candidate.predict),
            'post_audit_guard':score(cases,lambda utterance,claims: guarded_predict(candidate,utterance,claims))}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
