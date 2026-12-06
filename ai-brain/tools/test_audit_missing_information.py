#!/usr/bin/env python3
import copy
import json
import unittest
from audit_missing_information_results import DEFAULT, audit


class AuditMissingInformationTests(unittest.TestCase):
    def setUp(self):
        self.result = json.loads(DEFAULT.read_text())

    def test_saved_calculation_matches(self):
        report = audit(self.result)
        self.assertTrue(report['calculation_matches'], report)
        self.assertFalse(report['semantic_certification'])
        self.assertFalse(report['learning_improvement_established'])

    def test_corrupt_candidate_or_models_rejected(self):
        for change in ('status', 'model', 'resolution', 'missing', 'duplicate'):
            with self.subTest(change=change):
                data = copy.deepcopy(self.result)
                if change == 'status':
                    data['candidate_results'][0]['status'] = 'supported'
                elif change == 'model':
                    data['initial_models'][0]['eligible'] = True
                elif change == 'resolution':
                    data['candidate_results'][-1]['resolves_target'] = True
                elif change == 'missing':
                    data['candidate_results'].pop()
                else:
                    data['candidate_results'].append(copy.deepcopy(data['candidate_results'][0]))
                self.assertFalse(audit(data)['calculation_matches'])

    def test_source_hash_and_formula_changes_rejected(self):
        self.result['checker_sha256'] = 'not-a-valid-source-hash'
        self.assertFalse(audit(self.result)['calculation_matches'])
        self.result = json.loads(DEFAULT.read_text())
        self.result['formalization'] = '(approved -> eligible) AND approved'
        self.assertFalse(audit(self.result)['calculation_matches'])

    def test_invalid_records_rejected(self):
        for value in (None, [], {}, {'candidate_results': [None, {}]}):
            self.assertFalse(audit(value)['calculation_matches'])


if __name__ == '__main__':
    unittest.main()
