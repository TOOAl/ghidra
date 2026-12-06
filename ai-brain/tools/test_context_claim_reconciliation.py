#!/usr/bin/env python3
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.context_claim_reconciliation import Claim, reconcile


class ReconciliationTests(unittest.TestCase):
    def test_minutes_a005_and_a010_conflicting_speakers(self):
        for event, record, testimony in (('A005','이 팀장','김 부장'),('A010','장 대리','오 사원')):
            claims=[Claim(event,'first_speaker',record,'회의록' if event=='A005' else '채팅 기록','record'),
                    Claim(event,'first_speaker',testimony,'동석자 진술','testimony')]
            result=reconcile(claims,event,'first_speaker')
            self.assertEqual(result['status'],'conflict')
            self.assertEqual(result['attributed_value'],None)
            self.assertEqual({x['value'] for x in result['alternatives']},{record,testimony})
            self.assertFalse(result['actual_value_verified'])

    def test_audio_claim_is_not_audio_authentication(self):
        claims=[Claim('E08','speaker','문채원','파일 메타데이터','record'),
                Claim('E08','speaker','문도윤','발화 내 음성 확인 주장','testimony')]
        self.assertEqual(reconcile(claims,'E08','speaker')['status'],'conflict')
        self.assertEqual(reconcile(claims,'E08','actual_speaker')['status'],'missing')

    def test_single_claim_is_only_attributed_and_mismatched_event_ignored(self):
        claims=[Claim('A006','reporter','홍 과장','회의 진술','testimony',True),
                Claim('B','reporter','최 사원','다른 사건','record')]
        out=reconcile(claims,'A006','reporter')
        self.assertEqual(out['attributed_value'],'홍 과장')
        self.assertFalse(out['actual_value_verified'])
        self.assertEqual(out['answer_scope'],'attributed_claim_only')
        with self.assertRaises(ValueError): Claim('','x','y','z','record')


if __name__=='__main__':unittest.main()
