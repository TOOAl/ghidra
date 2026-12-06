#!/usr/bin/env python3
"""One-shot, predeclared author-development audit of the already saved student."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_situation_composition_audit import load_suite,audit_predictions

SUITE_SHA='2835ce44caddc7856136a82080943421ce0dc949169e4a16d43743c61227d077'
SNAPSHOT_SHA='19b9117c62eb457e77b2e9dc1c71b7887653377c4137c4ca532fd9c6ab4ffe54'


def main():
    source=ROOT/'evaluation/language_situation_composition_dev_v1.json'
    snapshot=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SUITE_SHA or\
            hashlib.sha256(snapshot.read_bytes()).hexdigest()!=SNAPSHOT_SHA:
        raise SystemExit('predeclared suite or student checkpoint changed: refuse audit')
    suite=load_suite(source)
    student=SituationSlotStudent.load_development(snapshot)
    predictions={c['id']:student.predict(c['utterance'],c['claims']) for c in suite['cases']}
    report={'origin':'authored_development_no_independent_claim',
            'suite_sha256':SUITE_SHA,'student_sha256':SNAPSHOT_SHA,
            'operating_weights_installed':False,
            'counts':audit_predictions(suite,predictions),
            'rows':[{'id':c['id'],'family':c['family'],
                     'answerable_by_author_gold':c['gold']['answerable'],
                     'status':predictions[c['id']]['status'],
                     'referent':predictions[c['id']]['referent'],
                     'state':predictions[c['id']]['state'],
                     'reason':predictions[c['id']].get('reason')}
                    for c in suite['cases']]}
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
