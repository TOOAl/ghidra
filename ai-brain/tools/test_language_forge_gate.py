import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_forge_gate import review_language_candidate


class LanguageForgeGateTests(unittest.TestCase):
    def setUp(self):
        self.evidence = dict.fromkeys(('same_cases_sha256', 'train_data_rights_checked',
            'independent_labels_reviewed', 'evaluation_unexposed', 'same_compute_budget',
            'distinct_checkpoint_hashes'), True)
        self.old = {'total': 10, 'answered': 10, 'wrong': 4, 'held': 0}

    def test_even_all_true_caller_flags_cannot_grant_promotion(self):
        result = review_language_candidate(self.old, {'total':10,'answered':10,'wrong':2,'held':0}, self.evidence)
        self.assertEqual(result['decision'], 'improvement_claim_needs_evidence_audit')
        self.assertFalse(result['weights_installed'])

    def test_exposure_or_rights_block_even_if_score_is_good(self):
        for key in ('evaluation_unexposed', 'train_data_rights_checked'):
            proof = dict(self.evidence, **{key:False})
            self.assertEqual(review_language_candidate(self.old,
                {'total':10,'answered':10,'wrong':0,'held':0}, proof)['decision'], 'blocked_missing_evidence')

    def test_abstention_is_not_improvement(self):
        result = review_language_candidate(self.old, {'total':10,'answered':2,'wrong':0,'held':8}, self.evidence)
        self.assertEqual(result['decision'], 'reject_or_hold')

    def test_invalid_and_uncomparable_denominators_rejected(self):
        with self.assertRaises(ValueError):
            review_language_candidate(self.old, {'total':9,'answered':9,'wrong':0,'held':0}, self.evidence)
        with self.assertRaises(ValueError):
            review_language_candidate(self.old, {'total':10,'answered':10,'wrong':11,'held':0}, self.evidence)
        with self.assertRaises(ValueError):
            review_language_candidate(self.old, self.old, dict(self.evidence, same_cases_sha256=1))


if __name__ == '__main__':
    unittest.main()
