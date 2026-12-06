#!/usr/bin/env python3
import hashlib
import json
import unittest
from compare_relation_projections import OUTPUT, ROOT, compare, examples, project


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.result = compare()
        self.rows = {r['pair_id']: r['checks'] for r in self.result['results']}

    def test_role_swap_lost_in_content_projection(self):
        row = self.rows['P1']
        self.assertTrue(row['unordered_content']['equal'])
        self.assertFalse(row['ordered_roles']['equal'])
        self.assertFalse(row['roles_mode_time']['equal'])

    def test_voice_normalization_is_supplied_not_learned(self):
        pair = examples()[1]
        self.assertNotEqual(pair['left_text'], pair['right_text'])
        self.assertEqual(pair['left'], pair['right'])
        self.assertTrue(all(v['matches_declared_relation'] for v in self.rows['P2'].values()))

    def test_roles_alone_lose_mode_and_time(self):
        for pid in ('P3', 'P4'):
            self.assertTrue(self.rows[pid]['ordered_roles']['equal'])
            self.assertFalse(self.rows[pid]['roles_mode_time']['equal'])

    def test_saved_results_and_source_hash_match(self):
        saved = json.loads((OUTPUT / 'results.json').read_text())
        digest = saved.pop('source_sha256')
        self.assertEqual(digest, hashlib.sha256((ROOT / 'tools/compare_relation_projections.py').read_bytes()).hexdigest())
        self.assertEqual(saved, self.result)
        self.assertFalse(saved['evaluation_ready'])
        self.assertFalse(saved['independent_semantic_review'])

    def test_unknown_projection_rejected(self):
        with self.assertRaises(ValueError):
            project(examples()[0]['left'], 'unimplemented_parser')


if __name__ == '__main__':
    unittest.main()
