#!/usr/bin/env python3
"""Provenance and annotation consistency tests, not semantic grading."""
import hashlib
import unittest
from prepare_question_focus_study import ROOT, build


class FocusStudyTests(unittest.TestCase):
    def test_source_hash_and_all_exact_spans(self):
        record = build()
        for key in ('source', 'explanation'):
            source = record[key]
            path = ROOT / source['path']
            self.assertEqual(source['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            text = path.read_text()
            spans = [source['span']] if key == 'explanation' else [source['passage'], *source['spans'].values()]
            for s in spans:
                self.assertEqual(s['quote'], text[s['start_character']:s['end_character_exclusive']])
            if key == 'source':
                full = source['passage']
                for s in source['spans'].values():
                    self.assertTrue(full['start_character'] <= s['start_character'] < s['end_character_exclusive'] <= full['end_character_exclusive'])

    def test_annotation_references_consistent_not_global_deletion(self):
        record = build()
        keys = set(record['source']['spans'])
        for q in record['questions']:
            groups = [set(q[name]) for name in ('focus', 'supporting_context', 'lower_priority_for_this_question')]
            self.assertTrue(groups[0])
            self.assertTrue(set.union(*groups) <= keys)
            for a in range(3):
                for b in range(a + 1, 3):
                    self.assertFalse(groups[a] & groups[b])
            self.assertTrue(q['preserve'])
        by_id = {q['id']: q for q in record['questions']}
        self.assertIn('background', by_id['reason']['focus'])
        self.assertNotIn('background', by_id['purpose']['focus'])
        self.assertIn('procedure', by_id['action']['focus'])

    def test_origin_and_non_training_accounting(self):
        r = build()
        self.assertEqual(1, sum(q['origin'] == 'provided_exam_question_18' for q in r['questions']))
        self.assertEqual(3, sum(q['origin'] == 'assistant_authored_diagnostic_not_exam_item' for q in r['questions']))
        self.assertFalse(r['model_inference'])
        self.assertFalse(r['independent_evaluation'])
        self.assertEqual(0, r['weight_updates'])

    def test_odd_form_selected_and_procedure_preserved(self):
        r = build()
        text = (ROOT / r['source']['path']).read_text()
        self.assertEqual(text.index('Dear students,'), r['source']['passage']['start_character'])
        self.assertIn('my office by the end of this week', r['source']['spans']['procedure']['quote'])
        self.assertIn('submit a proposal', r['source']['spans']['request']['quote'])


if __name__ == '__main__':
    unittest.main()
