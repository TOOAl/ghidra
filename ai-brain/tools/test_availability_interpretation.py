#!/usr/bin/env python3
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_interpretation import interpret


class InterpretationTests(unittest.TestCase):
    def test_first_failure_case(self):
        text = '정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.'
        result = interpret(text)
        self.assertEqual('throughout', result['scope'])
        self.assertEqual({'start':720,'end':900,'start_inclusive':True,'end_inclusive':False},result['interval'])
        for anchor in result['anchors']:
            self.assertEqual(anchor['text'],text[slice(*anchor['span'])])
        self.assertFalse(result['planning_authorized'])

    def test_components_recombine(self):
        for start, end in [('09:15','11:45'),('정오','16:30')]:
            for cue in ['어느 때라도','언제라도','내내']:
                with self.subTest(start=start, cue=cue):
                    result = interpret(f'{start}부터 {end} 직전까지는 {cue} 시간이 됩니다.')
                    self.assertEqual('throughout',result['scope'])

    def test_existential_is_not_throughout(self):
        self.assertEqual('some',interpret('정오부터 오후 세 시 전까지는 적어도 한 번은 시간이 있어요.')['scope'])

    def test_no_scope_invention(self):
        for text in ['정오부터 오후 세 시 전까지 시간이 됩니다.', '정오~15시 가능해요.', '어느 때라도 시간이 돼요.']:
            self.assertEqual('unknown',interpret(text)['scope'])

    def test_negation_exception_and_quotes_abstain(self):
        for text in ['정오부터 오후 세 시 전까지는 어느 때라도 시간이 되지는 않아요.',
                     '정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요. 다만 14시는 제외예요.',
                     '“정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.”라는 뜻인가요?']:
            self.assertEqual('unknown',interpret(text)['scope'])

    def test_invalid_boundaries_abstain(self):
        for start,end in [('25:00','26:00'),('13:60','15:00'),('15:00','12:00')]:
            self.assertEqual('unknown',interpret(f'{start}부터 {end} 전까지는 내내 시간이 됩니다.')['scope'])

    def test_invalid_input(self):
        self.assertEqual('invalid_input',interpret(None)['reason'])


if __name__ == '__main__':
    unittest.main()
