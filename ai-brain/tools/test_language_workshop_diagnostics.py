import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop_diagnostics import diagnose_development


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{'case_id': 'a', 'split': 'observed_development',
                       'helper': [0, 1], 'recipient': [2, 3], 'clause_state': 'affirmed'},
                      {'case_id': 'b', 'split': 'observed_development',
                       'helper': [0, 1], 'recipient': [2, 3], 'clause_state': 'denied'}]
        self.pred = [{'case_id': 'a', 'helper': [0, 1], 'recipient': [2, 3], 'state': 'denied'},
                     {'case_id': 'b', 'helper': [0, 1], 'recipient': None, 'state': 'affirmed'}]

    def test_overlapping_errors_and_null_not_abstention(self):
        result = diagnose_development(self.cases, self.pred)
        self.assertEqual(result['total'], 2)
        self.assertEqual(result['answered'], 1)
        self.assertEqual(result['raw_null'], 1)
        self.assertEqual(result['role_pair_wrong'], 1)
        self.assertEqual(result['state_wrong'], 2)
        self.assertEqual(result['joint_wrong'], 2)
        self.assertEqual(result['role_and_state_wrong'], 1)
        self.assertEqual(result['unsupported_confidence'], 'not_measured')

    def test_missing_duplicate_and_malformed_rejected(self):
        for predictions in (self.pred[:1], [self.pred[0]] * 2,
                            [self.pred[0], dict(self.pred[1], helper='invented')]):
            with self.assertRaises(ValueError):
                diagnose_development(self.cases, predictions)

    def test_local_receipt_counts_if_available(self):
        from brain_engine.language_workshop import LanguageWorkshop
        root = Path(__file__).resolve().parents[1]
        job = LanguageWorkshop(root).status()
        if job['status'] != 'complete':
            self.skipTest('no validated local development receipt')
        cases = json.loads((root/'state/language_understanding/single_help_trial02/cases.json').read_text())
        report = json.loads((root/'state/language_understanding/workshop_runs'/job['id']/'result.json').read_text())
        for arm in report['conditions']:
            dev = arm['training']['after']['development']
            result = diagnose_development(cases, dev['predictions'])
            self.assertEqual(result['joint_wrong'], 24-dev['counts']['all']['joint'])
            self.assertEqual(result['raw_null'], dev['counts']['all']['false_null'])

if __name__ == '__main__':
    unittest.main()
