import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_task_cycle import review_help_task
from test_help_claim_review import claim


class TaskCycleTests(unittest.TestCase):
    def test_wrong_claim_revises_then_correct_claim_still_requires_review(self):
        text = '마을은 다리를 도왔다'
        wrong = review_help_task(text, claim(text, 'helper', '다리', '다리', '도왔다'))
        self.assertEqual(wrong['state'], 'reject_under_template')
        self.assertEqual(wrong['cycle']['plan_revision'], 1)
        self.assertEqual(wrong['cycle']['history'][0]['cycle']['review']['decision'], 'revise')
        corrected = review_help_task(text, claim(text, 'helper', '마을', '마을', '도왔다'))
        self.assertEqual(corrected['state'], 'supported_under_template')
        self.assertEqual(corrected['cycle']['state'], 'planned')
        self.assertFalse(corrected['finding']['semantic_truth_verified'])

    def test_bounded_retry_same_cycle_preserves_first_error(self):
        text = '마을은 다리를 도왔다'
        result = review_help_task(text, claim(text, 'helper', '다리', '다리', '도왔다'),
            retry_claim=claim(text, 'helper', '마을', '마을', '도왔다', 'worker-B'))
        self.assertEqual(result['state'], 'retry_reviewed')
        self.assertEqual(result['first']['state'], 'reject_under_template')
        self.assertEqual(result['retry']['state'], 'supported_under_template')
        self.assertEqual(result['cycle']['history'][0]['cycle']['review']['decision'], 'revise')
        self.assertEqual(result['cycle']['review']['condition_checks'], ['satisfied', 'unknown'])
        self.assertEqual(result['cycle']['plan_revision'], 1)
        self.assertEqual(result['cycle']['state'], 'reviewed')
        self.assertEqual(result['semantic_decision'], 'pending_independent_evidence')
        self.assertEqual(result['cycle']['learning_candidates'], [])
        self.assertNotEqual(result['cycle']['delegation']['delegation_id'],
                            result['cycle']['history'][0]['cycle']['delegation']['delegation_id'])

    def test_unhandled_long_sentence_requests_evidence(self):
        text = '마을은 오래된 다리를 도왔다'
        result = review_help_task(text, claim(text, 'helper', '마을', '마을', '도왔다'))
        self.assertEqual(result['state'], 'ask_for_evidence')
        self.assertIn('부족한 문맥', result['cycle']['plan'][0])

    def test_stale_worker_claim_not_stored_as_valid_review(self):
        text = '마을은 다리를 도왔다'
        stale = claim(text, 'helper', '마을', '마을', '도왔다')
        result = review_help_task('마을은 강을 도왔다', stale)
        self.assertEqual(result['state'], 'invalid_candidate')
        self.assertEqual(result['cycle']['state'], 'awaiting_review')
        self.assertIsNone(result['cycle']['review'])


if __name__ == '__main__':
    unittest.main()
