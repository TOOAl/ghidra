#!/usr/bin/env python3
import copy
import json
import unittest
from audit_learning_cases import CONTRACT, audit_cases


def fixture():
    # Tool fixture only, not an independently reviewed language-evaluation case.
    return dict(case_id='fixture', source_kind='assistant_tool_fixture',
                source_reference='synthetic:test_audit_learning_cases', text='금요일 폐관은 18시다.',
                question='글에 따른 폐관 시각은?', target_proposition='금요일 폐관은 18시다.',
                scope_and_time='제시된 글의 일반 일정', allowed_background=[],
                evidence_support=[dict(start=0, end=13, quote='금요일 폐관은 18시다.')],
                evidence_refute=[], expected_status='supported', textual_status='supported',
                alternative_interpretations=[], review_status='pending', family_id='fixture_family',
                intervention_axis='scope', paired_case_id=None,
                exposure_history=['assistant tool fixture; not blind'], judgment_scope='text_internal',
                verification_requirement='not_requested',
                world_assessment=dict(status='not_checked', as_of=None, evidence_records=[],
                                      remaining_uncertainties=['실제 일정 미확인']))


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(CONTRACT.read_text())
        self.case = fixture()
        span = self.case['evidence_support'][0]
        span['end'] = len(self.case['text'])

    def audit(self, cases=None):
        return audit_cases([self.case] if cases is None else cases, self.contract)

    def test_text_supported_world_unchecked_is_valid_but_not_ready(self):
        r = self.audit()
        self.assertTrue(r['structural_pass'])
        self.assertFalse(r['evaluation_ready'])
        self.assertIn('semantic_review_incomplete', r['cases'][0]['blockers'])

    def test_world_confirmation_without_evidence_rejected(self):
        self.case['world_assessment'].update(status='corroborated', as_of='2026-11-08')
        self.assertFalse(self.audit()['structural_pass'])

    def test_span_and_status_mismatch(self):
        self.case['evidence_support'][0]['start'] = 1
        self.case['textual_status'] = self.case['expected_status'] = 'unknown'
        errors = self.audit()['cases'][0]['errors']
        self.assertIn('invalid_quote_span:evidence_support', errors)
        self.assertIn('evidence_presence_status_mismatch', errors)

    def test_world_scope_required_verification_blocks(self):
        self.case.update(judgment_scope='both', verification_requirement='required')
        r = self.audit()['cases'][0]
        self.assertTrue(r['structural_pass'])
        self.assertIn('required_verification_not_performed', r['blockers'])
        self.assertIn('world_evaluation_protocol_not_defined', r['blockers'])

    def test_duplicates_and_dangling_pair(self):
        other = copy.deepcopy(self.case)
        self.case['paired_case_id'] = 'absent'
        r = self.audit([self.case, other])
        self.assertIn('duplicate_case_id', r['cases'][1]['errors'])
        self.assertIn('invalid_pair_reference', r['cases'][0]['errors'])

    def test_malformed_input_does_not_crash(self):
        for cases in (None, {}, [], [None], [{}]):
            self.assertFalse(self.audit(cases if cases is not None else {})['structural_pass'])
        self.case['textual_status'] = {}
        self.case['evidence_support'] = [None]
        self.case['world_assessment']['evidence_records'] = [None]
        self.assertFalse(self.audit()['structural_pass'])

    def test_review_label_never_authorizes_evaluation(self):
        self.case['review_status'] = 'reviewed'
        self.assertFalse(self.audit()['evaluation_ready'])

    def test_source_dependency_metadata_required(self):
        self.case['world_assessment'].update(status='contested', as_of='2026-11-08',
                                            evidence_records=[{'source_reference': 'fixture'}])
        self.assertIn('world_record_nonempty:dependency_group', self.audit()['cases'][0]['errors'])


if __name__ == '__main__':
    unittest.main()
