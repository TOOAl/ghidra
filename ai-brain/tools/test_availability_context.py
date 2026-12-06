#!/usr/bin/env python3
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_context import interpret_context, FRAME

FULL = FRAME + '그 구간에서 가능한 시간이 일부 있다는 뜻이 아니라 그 구간 전체에서 언제나 가능하다는 뜻이다.'
SOME = FRAME + '그 구간 내내 가능하다는 뜻은 아니고, 그 안에 가능한 시간대가 하나 이상 있다는 뜻이다.'
BODY = '12:00~15:00에 시간이 됩니다.'


class ContextTests(unittest.TestCase):
    def test_same_body_different_context(self):
        self.assertEqual('throughout', interpret_context(BODY,FULL)['scope'])
        self.assertEqual('some', interpret_context(BODY,SOME)['scope'])
        self.assertEqual('unknown', interpret_context(BODY)['scope'])

    def test_reading_rejection_not_negative_availability(self):
        full, some = interpret_context(BODY,FULL), interpret_context(BODY,SOME)
        self.assertEqual(['some_only_reading'],full['rejected_readings'])
        self.assertEqual(['throughout_reading'],some['rejected_readings'])
        self.assertEqual([],full['negative_availability_intervals'])
        self.assertEqual([],some['negative_availability_intervals'])

    def test_exact_context_anchors(self):
        for context in (FULL,SOME):
            for anchor in interpret_context(BODY,context)['context_anchors']:
                self.assertEqual(anchor['text'], context[slice(*anchor['span'])])

    def test_time_recombination_without_case_ids(self):
        result = interpret_context('09:15~11:45에 시간이 됩니다.',FULL)
        self.assertEqual(555,result['interval']['start'])
        self.assertEqual(705,result['interval']['end'])
        self.assertIsNone(result['interval']['start_inclusive'])
        self.assertIsNone(result['interval']['end_inclusive'])

    def test_other_person_date_or_unframed_context_abstain(self):
        for context in [FULL.replace('화자는','다른 사람은'), FULL.replace('같은 날','다음 날'), FULL[len(FRAME):]]:
            self.assertEqual('unknown',interpret_context(BODY,context)['scope'])

    def test_questions_quotes_and_extra_clause_abstain(self):
        for context in [FULL+' 정말인가?', '“'+FULL+'”', SOME+' 다만 14시는 안 된다.']:
            self.assertEqual('unknown',interpret_context(BODY,context)['scope'])

    def test_rejected_reading_alone_insufficient(self):
        self.assertEqual('unknown',interpret_context(BODY,FRAME+'그 구간 내내 가능하다는 뜻은 아니고, 아직 모른다.')['scope'])

    def test_conflicting_correction_abstain(self):
        context = FRAME+'그 구간 내내 가능하다는 뜻은 아니고, 그 구간 전체에서 언제나 가능하다는 뜻이다.'
        self.assertEqual('unknown',interpret_context(BODY,context)['scope'])

    def test_invalid_time_abstain(self):
        self.assertEqual('unknown',interpret_context('25:00~26:00에 시간이 됩니다.',FULL)['scope'])

    def test_unrecognized_context_not_silently_ignored(self):
        self.assertEqual('unknown',interpret_context('정오부터 오후 세 시 전까지는 내내 시간이 돼요.','다음 날은 불가능하다.')['scope'])

    def test_no_action_or_purpose_inference(self):
        result = interpret_context(BODY,FULL)
        self.assertFalse(result['planning_authorized'])
        self.assertIsNone(result['plan'])
        self.assertEqual('unmeasured',result['purpose'])


if __name__ == '__main__':
    unittest.main()
