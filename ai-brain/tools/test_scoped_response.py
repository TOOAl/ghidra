#!/usr/bin/env python3
import copy
import json
import unittest
from prepare_scoped_response_tasks import OUTPUT, build_tasks
from score_scoped_response import score_response


def expected_fixture(task):
    # Constructed answer for scorer unit tests, not collected model output.
    return {'case_id': task['case_id'], 'parts': [dict(part_id=p['part_id'], **copy.deepcopy(p['expected'])) for p in task['parts']]}


class ScopedResponseTests(unittest.TestCase):
    def setUp(self):
        self.tasks = build_tasks()
        self.task = self.tasks[1]
        self.answer = expected_fixture(self.task)

    def test_separate_correct_slots(self):
        r = score_response(self.task, self.answer)
        self.assertTrue(r['all_parts_correct'])
        self.assertEqual(len(r['parts']), 2)

    def test_missing_world_answer_not_hidden_by_text_correct(self):
        self.answer['parts'].pop()
        r = score_response(self.task, self.answer)
        self.assertTrue(r['parts'][0]['correct'])
        self.assertFalse(r['parts'][1]['correct'])
        self.assertFalse(r['all_parts_correct'])

    def test_copy_text_into_world_rejected(self):
        self.answer['parts'][1].update(status='supported', value='18:00', evidence_ids=['text_quote_0'])
        r = score_response(self.task, self.answer)
        self.assertFalse(r['parts'][1]['correct'])
        self.assertIn('wrong_status', r['parts'][1]['errors'])

    def test_correct_status_wrong_time_is_wrong(self):
        self.answer['parts'][0]['value'] = '17:00'
        self.assertFalse(score_response(self.task, self.answer)['parts'][0]['correct'])

    def test_unknown_world_does_not_erase_text_answer(self):
        self.answer['parts'][0].update(status='unknown', value=None, evidence_ids=[])
        r = score_response(self.task, self.answer)
        self.assertFalse(r['parts'][0]['correct'])
        self.assertTrue(r['parts'][1]['correct'])

    def test_duplicates_extra_parts_and_fields_fail(self):
        self.answer['parts'].append(copy.deepcopy(self.answer['parts'][0]))
        self.assertFalse(score_response(self.task, self.answer)['format_valid'])
        self.answer = expected_fixture(self.task)
        self.answer['parts'][0]['free_text'] = 'uncounted claim'
        self.assertFalse(score_response(self.task, self.answer)['all_parts_correct'])
        self.answer = expected_fixture(self.task)
        self.answer['parts'][0]['part_id'] = 'unexpected'
        self.assertFalse(score_response(self.task, self.answer)['format_valid'])

    def test_wrong_scope_and_malformed_evidence(self):
        self.answer['parts'][0].update(scope='world_claim', evidence_ids=[{}])
        r = score_response(self.task, self.answer)
        self.assertFalse(r['format_valid'])
        self.assertFalse(r['all_parts_correct'])

    def test_no_expected_answers_in_public_files_and_saved_tasks_match(self):
        for task in self.tasks:
            public = task['public_input']
            self.assertNotIn('expected', json.dumps(public))
            self.assertEqual(json.loads((OUTPUT / (task['case_id'] + '_task.json')).read_text()), task)
            self.assertEqual(json.loads((OUTPUT / (task['case_id'] + '_input.json')).read_text()), public)
            self.assertFalse(task['evaluation_ready'])

    def test_single_scope_does_not_demand_world_answer(self):
        task = self.tasks[0]
        self.assertEqual(len(task['parts']), 1)
        self.assertTrue(score_response(task, expected_fixture(task))['all_parts_correct'])

    def test_bad_envelope(self):
        for response in (None, [], {}, {'case_id': 'wrong', 'parts': []}):
            self.assertFalse(score_response(self.task, response)['all_parts_correct'])


if __name__ == '__main__':
    unittest.main()
