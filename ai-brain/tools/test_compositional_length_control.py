#!/usr/bin/env python3
import unittest
from run_compositional_length_control import build, pool, audit, encode


class ControlTests(unittest.TestCase):
    def test_training_and_identifiability_manifest(self):
        rows = build()
        self.assertEqual(208, len(rows))
        self.assertEqual(96, len(pool(rows, 'original_queries')))
        self.assertEqual(120, len(pool(rows, 'length_enriched_queries')))
        for row in rows:
            self.assertEqual((179,), encode([s['output'] for s in row['support']], row['query']).shape)

    def test_same_family_length_control(self):
        rows = build()
        for arm, expected in [('original_queries', False), ('length_enriched_queries', True)]:
            held = [a for a in audit(rows, pool(rows, arm)) if a['family_kind'] == 'familiar' and a['template'] == 'repeat_pair']
            self.assertEqual(24, len(held))
            self.assertTrue(all(a['same_family_length_match'] == expected for a in held))
            self.assertFalse(any(a['query_overlap'] for a in held))

    def test_target_overlap_separately_counted(self):
        rows = build()
        held = [a for a in audit(rows, pool(rows, 'length_enriched_queries')) if a['family_kind'] == 'familiar' and a['template'] == 'repeat_pair']
        self.assertEqual(12, sum(a['same_grammar_target_overlap'] for a in held))
        self.assertEqual(12, sum(not a['same_grammar_target_overlap'] for a in held))


if __name__ == '__main__':
    unittest.main()
