#!/usr/bin/env python3
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_interpretation import interpret
from brain_engine.meeting_request import assess_meeting_request, interpretation_digest

TEXT='가상인물 A의 일정에서 2026-11-09에 13:00에 시작하는 30분 회의가 가능한지 검토해 주세요.'


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.evidence=interpret('정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.')
        self.scope={'person':'가상인물 A','date':'2026-11-09','source_id':'synthetic-evidence-1',
                    'interpretation_sha256':interpretation_digest(self.evidence)}

    def assess(self,text=TEXT,scope=None):
        return assess_meeting_request(self.evidence,text,evidence_scope=self.scope if scope is None else scope)

    def test_default_missing_scope_no_proposal(self):
        result=assess_meeting_request(self.evidence,TEXT)
        self.assertIsNone(result['assessment']['proposal'])
        self.assertEqual('missing_evidence_scope',result['evidence_binding']['status'])

    def test_record_match_not_truth_certification(self):
        result=self.assess()
        self.assertIsNotNone(result['assessment']['proposal'])
        self.assertFalse(result['evidence_binding']['record_verified'])
        self.assertFalse(result['execution_authorized'])

    def test_other_person_or_date_no_proposal(self):
        for old,new in [('가상인물 A','가상인물 B'),('2026-11-09','2026-11-10')]:
            with self.subTest(new=new):
                result=self.assess(TEXT.replace(old,new))
                self.assertIsNone(result['assessment']['proposal'])
                self.assertEqual('recorded_scope_mismatch',result['evidence_binding']['status'])

    def test_stale_content_link_no_proposal(self):
        self.evidence['interval']['end']=1000
        result=self.assess()
        self.assertEqual('stale_or_different_interpretation',result['evidence_binding']['status'])
        self.assertIsNone(result['assessment']['proposal'])

    def test_missing_source_or_digest_or_invalid_date(self):
        for key,value in [('source_id',''),('interpretation_sha256',''),('date','2026-02-30')]:
            self.assertIsNone(self.assess(scope={**self.scope,key:value})['assessment']['proposal'])

    def test_no_alias_guessing(self):
        result=self.assess(TEXT.replace('가상인물 A','A'))
        self.assertEqual('recorded_scope_mismatch',result['evidence_binding']['status'])

    def test_request_missing_scope_still_asks(self):
        result=self.assess('회의가 가능한지 확인해 주세요.')
        self.assertEqual('request_scope_incomplete',result['evidence_binding']['status'])
        self.assertIn('person',result['assessment']['missing'])
        self.assertIsNone(result['assessment']['proposal'])

    def test_input_not_mutated(self):
        before=copy.deepcopy((self.scope,self.evidence))
        self.assess()
        self.assertEqual(before,(self.scope,self.evidence))

    def test_same_names_still_not_identity_verification(self):
        result=self.assess()
        self.assertIn('names_are_not_identity_proof',result['evidence_binding']['limits'])


if __name__=='__main__':
    unittest.main()
