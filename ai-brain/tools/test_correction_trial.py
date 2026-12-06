import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.correction_trial import run_trial, summarize_trials


def case(id, actual, claim, proposal):
    return {'id': id, 'turns': [{'role': 'assistant', 'text': '먼저 확인하자'},
                                {'role': actual, 'text': '먼저 확인하자는 말은 누구 것이지?'}],
            'index': 1, 'claim': claim, 'proposal': proposal}


class CorrectionTrialTests(unittest.TestCase):
    def test_error_detected_and_proposed_fix_rechecked(self):
        result = run_trial(case('a', 'user', 'assistant', 'user'))
        self.assertEqual((result['before'], result['after'], result['action']),
                         ('contradicted', 'supported', 'corrected_under_metadata'))
        self.assertFalse(result['world_truth_verified'])

    def test_bad_fix_and_already_right_are_distinct(self):
        self.assertEqual(run_trial(case('b', 'tool', 'assistant', 'user'))['action'], 'still_wrong')
        self.assertEqual(run_trial(case('c', 'user', 'user', 'user'))['action'], 'no_detected_error')

    def test_denominator_and_unique_ids(self):
        results = summarize_trials([case('a', 'user', 'assistant', 'user'),
                                    case('b', 'tool', 'assistant', 'user'),
                                    case('c', 'user', 'user', 'user')])
        self.assertEqual({k: results[k] for k in ('total', 'initial_wrong', 'proposed_wrong', 'corrected')},
                         {'total': 3, 'initial_wrong': 2, 'proposed_wrong': 1, 'corrected': 1})
        with self.assertRaises(ValueError):
            summarize_trials([case('a', 'user', 'user', 'user')] * 2)

    def test_malformed_evidence_rejected(self):
        bad = case('bad', 'user', 'assistant', 'user')
        bad['turns'][1]['role'] = 'system'
        with self.assertRaises(ValueError):
            run_trial(bad)
        bad = case('bad', 'user', 'assistant', 'user')
        bad['index'] = True
        with self.assertRaises(ValueError):
            run_trial(bad)
        bad = case('bad', 'user', 'assistant', 'user')
        bad['turns'][1]['text'] = 'tampered'
        self.assertNotEqual(run_trial(bad)['evidence_sha256'],
                            run_trial(case('bad', 'user', 'assistant', 'user'))['evidence_sha256'])


if __name__ == '__main__':
    unittest.main()
