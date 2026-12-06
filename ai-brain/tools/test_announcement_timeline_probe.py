#!/usr/bin/env python3
import json
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.announcement_timeline_probe import probe

ROOT=Path(__file__).resolve().parents[1]

class TimelineTests(unittest.TestCase):
    def test_candidate_a008_detects_contradiction_not_implementation(self):
        cases=json.loads((ROOT/'evaluation/arena_chat_candidate_inputs_v1.json').read_text())['sets'][0]['cases']
        text=next(c[1] for c in cases if c[0]=='008')
        r=probe(text)
        self.assertEqual(r['status'],'notice_claims_only')
        self.assertEqual(r['notices'][1]['claimed_shift_days'],7)
        self.assertEqual(r['notices'][1]['date_shift_days'],14)
        self.assertEqual(r['notices'][2]['implied_planned_start'],'02-15')
        self.assertEqual(r['inconsistency_reasons'],['stated_shift_vs_calendar'])
        self.assertFalse(r['actual_implementation_verified'])

    def test_rejects_unseen_surface_and_invalid_dates(self):
        self.assertEqual(probe('2월 14일에 요금이 올랐다')['status'],'held')
        self.assertEqual(probe('1월 10일에 "2월 1일부터 인상"이라는 안내문이 붙었고, '
                               '1월 25일에 "2월 15일로 일주일 미루겠다"는 추가 공지가 떴으며, '
                               '2월 30일에 "내일부터 바로 시행한다"는 문자가 왔다.')['reason'],'invalid_date')
        text=json.loads((ROOT/'evaluation/arena_chat_candidate_inputs_v1.json').read_text())['sets'][0]['cases'][7][1]
        self.assertEqual(probe(text.replace('2월 14일에','2월 14일에 실제 요금 인상이 확인되어, '))['status'],'held')

if __name__=='__main__':unittest.main()
