import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_v5_transfer import ROOT, audit


class RecordedV5AuditTests(unittest.TestCase):
    def test_existing_recorded_run_is_not_independent(self):
        cases = ROOT/'state/language_understanding/single_help_trial02/cases.json'
        result = ROOT/'state/language_understanding/help_role_token_v5_run01/result.json'
        if not cases.is_file() or not result.is_file():
            self.skipTest('optional local checkpoint/run report unavailable')
        r = audit(cases,result)
        self.assertTrue(r['already_observed_development'])
        self.assertEqual(r['conditions']['V5-Joint']['wrong_among_answered'], 5)
        self.assertEqual(r['conditions']['V5-Joint']['total'], 24)
        self.assertFalse(r['conditions']['V5-Joint']['independent_evaluation_proven'])


if __name__ == '__main__':
    unittest.main()
