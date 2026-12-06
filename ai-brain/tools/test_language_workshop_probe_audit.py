import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop_probe_audit import audit_probe


class ProbeAuditTests(unittest.TestCase):
    def test_distinguishes_role_and_boundary_errors(self):
        cases=[{'id':'a','helper':'민수','recipient':'지수','state':'affirmed'},
               {'id':'b','helper':'도윤','recipient':'서연','state':'denied'}]
        pred=[{'id':'a','helper':'민','recipient':'민수','state':'affirmed'},
              {'id':'b','helper':None,'recipient':'서연을','state':'affirmed'}]
        rows=audit_probe(cases,pred)
        self.assertEqual(rows[0]['role_quotes'],{'helper':'partial_gold_quote',
                                                 'recipient':'other_role_quote'})
        self.assertEqual(rows[1]['role_quotes'],{'helper':'raw_null_not_calibrated_abstention',
                                                 'recipient':'contains_gold_with_extra_text'})
        self.assertFalse(rows[1]['state_exact'])
        self.assertFalse(any(r['joint_exact'] for r in rows))

    def test_duplicate_and_missing_cases_rejected(self):
        cases=[{'id':'a','helper':'A','recipient':'B','state':'affirmed'}]
        for pred in ([],[{'id':'a'},{'id':'a'}]):
            with self.assertRaises(ValueError):audit_probe(cases,pred)

if __name__ == '__main__':unittest.main()
