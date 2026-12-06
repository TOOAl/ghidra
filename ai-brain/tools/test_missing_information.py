#!/usr/bin/env python3
import unittest
from check_missing_information import analyze, base, classify, worlds


class MissingInformationTests(unittest.TestCase):
    def setUp(self):
        self.result = analyze()
        self.rows = {r['candidate_id']: r for r in self.result['candidate_results']}

    def test_initial_countermodels_share_approval_but_disagree_on_eligibility(self):
        models = self.result['initial_models']
        self.assertTrue(all(base(w) and w['approved'] for w in models))
        self.assertEqual({w['eligible'] for w in models}, {True, False})
        self.assertEqual(self.result['initial_status'], 'unknown')

    def test_repetition_and_irrelevance_do_not_resolve(self):
        self.assertEqual(self.rows['repeat_approval']['remaining_models'], self.result['initial_models'])
        self.assertEqual(self.rows['unrelated_fact']['status'], 'unknown')
        self.assertLess(len(self.rows['unrelated_fact']['remaining_models']), len(self.result['initial_models']))

    def test_resolution_can_be_positive_or_negative(self):
        self.assertEqual(self.rows['sufficient_rule']['status'], 'supported')
        self.assertEqual(self.rows['direct_eligibility']['status'], 'supported')
        self.assertEqual(self.rows['direct_ineligibility']['status'], 'refuted')
        for key in ('sufficient_rule', 'direct_eligibility', 'direct_ineligibility'):
            self.assertTrue(self.rows[key]['resolves_target'])

    def test_inconsistency_is_not_vacuous_success(self):
        row = self.rows['contradict_approval']
        self.assertEqual(row['remaining_models'], [])
        self.assertEqual(row['status'], 'inconsistent_premises')
        self.assertFalse(row['resolves_target'])
        self.assertEqual(classify([]), 'inconsistent_premises')

    def test_state_space_exhaustive_and_unique(self):
        self.assertEqual(len(worlds()), 8)
        self.assertEqual(len({tuple(w.values()) for w in worlds()}), 8)
        self.assertEqual(len(self.rows), 6)


if __name__ == '__main__':
    unittest.main()
