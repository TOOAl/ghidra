import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.model_candidate_review import review_role_span


class CandidateReviewTests(unittest.TestCase):
    def test_observed_fragment_proposes_not_certifies(self):
        text = '하린이 준호를 도와주면 일정이 빨라질 것이다.'
        r = review_role_span(text, {'span': [0,1], 'role': 'helper'})
        self.assertEqual((r['decision'], r['candidate']), ('propose_boundary_only', '하린'))
        self.assertFalse(r['role_verified'])

    def test_grossly_wrong_span_not_rewritten(self):
        text = '지연이 민호의 이삿짐을 옮겨 주었다.'
        start = text.index('민호')
        r = review_role_span(text, {'span': [start,start+9], 'role': 'helper'})
        self.assertEqual(r['decision'], 'needs_role_evidence')
        self.assertIsNone(r['candidate'])

    def test_abstention_and_invalid_spans(self):
        self.assertEqual(review_role_span('누군가 돕는다', {'span':None,'role':'helper'})['decision'], 'hold')
        with self.assertRaises(ValueError):
            review_role_span('안녕', {'span':[0,5], 'role':'helper'})


if __name__ == '__main__':
    unittest.main()
