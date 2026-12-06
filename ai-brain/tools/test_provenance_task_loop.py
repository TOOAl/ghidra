import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.provenance_task_loop import plan_provenance_question, review_provenance_result


class TaskLoopTests(unittest.TestCase):
    def setUp(self):
        self.turns = [{'role': 'assistant', 'text': '근거를 확인하자'},
                      {'role': 'user', 'text': '“근거를 확인하자”는 누가 쓴 말이고 왜 빨간색인가?'}]

    def test_question_to_plan_to_conflict_and_followup(self):
        plan = plan_provenance_question('이 메시지는 누가 썼고 왜 빨간색인가?')
        self.assertEqual(plan['needs'], ['trusted_message_role', 'ui_rendering_evidence'])
        self.assertEqual(len(plan['delegations']), 2)
        wrong = review_provenance_result(plan, turns=self.turns, turn_index=1,
                                         claimed_sender='assistant')
        self.assertEqual(wrong['next_action'], 'revise_plan')
        self.assertEqual(wrong['contradictions'], ['sender_claim_vs_role_metadata'])
        self.assertIn('ui_rendering_evidence', wrong['missing'])
        revised = review_provenance_result(plan, turns=self.turns, turn_index=1,
                                           claimed_sender='user')
        self.assertEqual(revised['next_action'], 'ask_for_evidence')
        self.assertEqual(revised['findings']['sender']['decision'], 'supported_under_metadata')

    def test_unrecognized_question_does_not_fabricate_a_plan(self):
        self.assertEqual(plan_provenance_question('고구려 정책은 누구를 도왔나?')['status'], 'abstain')
        self.assertEqual(plan_provenance_question('왜 빨간 자동차인가?')['status'], 'abstain')
        with self.assertRaises(ValueError):
            review_provenance_result({'status': 'abstain'}, turns=self.turns, turn_index=1)

    def test_screenshot_label_not_rendering_proof(self):
        plan = plan_provenance_question('메시지 글씨는 왜 빨간색인가?')
        result = review_provenance_result(plan, turns=self.turns, turn_index=1,
                                          ui_cause='오류', ui_evidence={'kind': 'screenshot', 'reference': 'image'})
        self.assertEqual(result['next_action'], 'ask_for_evidence')
        self.assertIn('trusted_ui_render_trace', result['missing'])


if __name__ == '__main__':
    unittest.main()
