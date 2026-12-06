import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.split_overlap_audit import audit_split


class SplitAuditTests(unittest.TestCase):
    def test_nfc_and_whitespace_overlap(self):
        result = audit_split([{'id': 't', 'text': '가  도움'}],
                             [{'id': 'e', 'text': '가\n도움'}])
        self.assertFalse(result['exact_split_clean'])
        self.assertEqual(result['exact_overlaps'][0]['train_ids'], ['t'])
        self.assertNotIn('도움', str(result))
        self.assertFalse(result['independent_evaluation_proven'])

    def test_distinct_does_not_certify_independence(self):
        r = audit_split([{'id': 't', 'text': '돕는다'}], [{'id': 'e', 'text': '돕지 않는다'}])
        self.assertTrue(r['exact_split_clean'])
        self.assertFalse(r['independent_evaluation_proven'])

    def test_reject_bad_records(self):
        with self.assertRaises(ValueError):
            audit_split([{'id': 'x', 'text': 'a'}, {'id': 'x', 'text': 'b'}], [])
        with self.assertRaises(ValueError):
            audit_split([{'id': 'x', 'text': ' '}], [])


if __name__ == '__main__':
    unittest.main()
