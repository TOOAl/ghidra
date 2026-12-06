"""Development fixture: a corrected source attribution must force plan revision.

This is a simulated core lifecycle, NOT integration into the chat transport.
"""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cognitive_cycle import CognitiveCycle
from brain_engine.turn_provenance import check_attribution


class ProvenanceCycleTests(unittest.TestCase):
    def test_correction_revises_plan_instead_of_keeping_wrong_story(self):
        turns = [{'role': 'assistant', 'text': '근거로 결론을 검토하자'},
                 {'role': 'user', 'text': '“근거로 결론을 검토하자”가 왜 빨간가?'}]
        finding = check_attribution(turns, 1, current_sender='assistant',
                                    quoted_text='근거로 결론을 검토하자', quoted_origin='assistant')
        self.assertEqual(finding['decision'], 'revise')
        self.assertEqual(finding['checks']['current_sender'], 'contradicted')
        self.assertEqual(finding['checks']['quoted_origin'], 'supported')
        c = CognitiveCycle('사용자 질문에 답한다',
                           ['현재 발신자와 인용 원출처를 나눈다', '색의 원인은 확인되지 않으면 모른다고 한다'],
                           ['표시 원인을 확인', '답을 검토'])
        c.delegate('screen inspector', 'color reason')
        c.receive('색의 원인 불명', 'screenshot fixture')
        c.review(finding['decision'],
                 ['violated' if finding['checks']['current_sender'] == 'contradicted' else 'satisfied',
                  'unknown' if finding['observed']['ui_color_cause'] == 'unknown' else 'satisfied'],
                 ['user role metadata', 'screenshot'], '발신자를 내 답변으로 잘못 묶었다')
        c.revise_plan(['사용자 발신과 assistant 인용 원출처를 분리', 'UI 원인은 미확인으로 답한다'],
                      '발화자 귀속 오류 정정')
        self.assertEqual(finding['observed']['current_sender'], 'user')
        self.assertEqual(finding['observed']['quoted_origin'], 'assistant')
        self.assertEqual(c.snapshot()['state'], 'planned')
        self.assertEqual(c.snapshot()['plan_revision'], 1)
        self.assertEqual(c.snapshot()['history'][0]['cycle']['review']['decision'], 'revise')
        self.assertEqual(c.snapshot()['learning_candidates'], [])


if __name__ == '__main__':
    unittest.main()
