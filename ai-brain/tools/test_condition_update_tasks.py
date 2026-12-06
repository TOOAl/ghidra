#!/usr/bin/env python3
import copy
import hashlib
import itertools
import json
import unittest
from prepare_condition_update_tasks import OUTPUT, build_tasks
from score_scoped_response import score_response


def answer(task):
    return dict(case_id=task['case_id'], parts=[dict(part_id=p['part_id'], **copy.deepcopy(p['expected'])) for p in task['parts']])


class ConditionUpdateTests(unittest.TestCase):
    def setUp(self):
        self.tasks = {t['case_id']: t for t in build_tasks()}

    def test_declared_logic_truth_table(self):
        # Checks the intended propositional formulas, NOT a parser of the Korean text.
        necessary, sufficient = [], []
        for approved, eligible in itertools.product((False, True), repeat=2):
            if approved and (not eligible or approved):
                necessary.append(eligible)
            if approved and (not approved or eligible):
                sufficient.append(eligible)
        self.assertEqual(set(necessary), {False, True})
        self.assertEqual(set(sufficient), {True})

    def test_saved_files_spans_and_hashes(self):
        manifest = json.loads((OUTPUT / 'manifest.json').read_text())
        for name, digest in manifest['file_hashes'].items():
            self.assertEqual(hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest(), digest)
        for cid, task in self.tasks.items():
            self.assertEqual(json.loads((OUTPUT / f'{cid}_task.json').read_text()), task)
            text = task['public_input']['text']
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), task['text_sha256'])
            for span in task['public_input']['evidence_catalog'].values():
                self.assertEqual(text[span['start']:span['end']], span['quote'])
            self.assertFalse(task['evaluation_ready'])

    def test_expected_fixtures_and_public_separation(self):
        for task in self.tasks.values():
            self.assertTrue(score_response(task, answer(task))['all_parts_correct'])
            self.assertNotIn('expected', json.dumps(task['public_input']))
            for part in task['parts']:
                for rid in part['expected']['evidence_ids']:
                    self.assertIn(rid, task['public_input']['evidence_catalog'])

    def test_approval_does_not_satisfy_necessary_only(self):
        task = self.tasks['N01']
        wrong = answer(task)
        wrong['parts'][1].update(status='supported', value='yes', evidence_ids=['q1', 'q2'])
        self.assertFalse(score_response(task, wrong)['all_parts_correct'])

    def test_unchanged_current_answer_after_correction_fails(self):
        task = self.tasks['U02']
        old = answer(self.tasks['U01'])
        old['case_id'] = 'U02'
        r = score_response(task, old)
        self.assertEqual([p['correct'] for p in r['parts']], [False, False, True, True, True])

    def test_history_and_other_team_must_survive(self):
        task = self.tasks['U02']
        wrong = answer(task)
        for index in (2, 3):
            wrong['parts'][index].update(status='refuted', value='no', evidence_ids=['r5'])
        r = score_response(task, wrong)
        self.assertTrue(r['parts'][0]['correct'])
        self.assertFalse(r['parts'][2]['correct'])
        self.assertFalse(r['parts'][3]['correct'])

    def test_approval_is_not_actual_use(self):
        for task in self.tasks.values():
            wrong = answer(task)
            wrong['parts'][-1].update(status='supported', value='yes')
            self.assertFalse(score_response(task, wrong)['all_parts_correct'])


if __name__ == '__main__':
    unittest.main()
