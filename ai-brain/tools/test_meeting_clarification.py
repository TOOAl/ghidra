#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_clarification import clarify_participant

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'


class ClarificationTests(unittest.TestCase):
    def test_explicit_name_does_not_resolve_calendars_or_full_list(self):
        result=clarify_participant(TEXT,'가상인물 B입니다.')
        analysis=result['analysis']
        roles=analysis['participant_structure']
        self.assertEqual('가상인물 B',roles['omitted_participant_identity'])
        self.assertFalse(roles['participant_list_complete'])
        self.assertIsNone(roles['participant_count'])
        self.assertIsNone(roles['availability_owner_identity'])
        self.assertIn('availability_owner_binding',analysis['unresolved'])
        self.assertFalse(analysis['participant_clarification']['verified'])
        self.assertIsNone(analysis['planning_request'])
        self.assertIn('외에 회의에 참석하는 사람이 더 있나요',result['explanation']['text'])

    def test_self_without_reference_not_named(self):
        result=clarify_participant(TEXT,'저입니다.')
        self.assertIsNone(result['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertIn('어떤 이름으로 구분',result['explanation']['text'])

    def test_self_with_reference_conditional_not_authenticated(self):
        result=clarify_participant(TEXT,'저입니다.',speaker_reference={'name':'가상인물 B','source':'synthetic speaker fixture'})
        self.assertEqual('가상인물 B',result['analysis']['participant_structure']['speaker_identity'])
        self.assertIn('실제 신원은 검증하지 않았습니다',result['explanation']['text'])
        self.assertFalse(result['execution_authorized'])

    def test_same_name_does_not_mean_self_meeting(self):
        result=clarify_participant(TEXT,'가상인물 A입니다.')
        self.assertIsNone(result['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertIn('이름이 같은 다른 사람',result['explanation']['text'])

    def test_unsupported_answer_does_not_invent_identity(self):
        for answer in ['그 사람입니다.','가상인물 B입니다. 하지만 다른 사람일 수도 있어요.','“가상인물 B입니다.”',None]:
            result=clarify_participant(TEXT,answer)
            self.assertIsNone(result['analysis']['participant_structure']['omitted_participant_identity'])

    def test_changed_or_retracted_answer_not_retained(self):
        first=clarify_participant(TEXT,'가상인물 B입니다.')
        changed=clarify_participant(TEXT,'가상인물 C입니다.')
        withdrawn=clarify_participant(TEXT,'모르겠습니다.')
        self.assertEqual('가상인물 B',first['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertEqual('가상인물 C',changed['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertIsNone(withdrawn['analysis']['participant_structure']['omitted_participant_identity'])

    def test_original_unsupported_stays_unresolved(self):
        result=clarify_participant('다음에 회의해요.','가상인물 B입니다.')
        self.assertEqual('original_sentence_unresolved',result['analysis']['participant_clarification']['status'])
        self.assertEqual({},result['analysis']['asserted_conditions'])

    def test_answer_anchor_and_reference_copy(self):
        answer='가상인물 B입니다.'
        record=clarify_participant(TEXT,answer)['analysis']['participant_clarification']
        anchor=record['answer_anchor']
        self.assertEqual(anchor['text'],answer[slice(*anchor['span'])])
        ref={'name':'가상인물 B','source':'synthetic speaker fixture'}
        result=clarify_participant(TEXT,'저입니다.',speaker_reference=ref)
        ref['name']='changed'
        self.assertEqual('가상인물 B',result['analysis']['participant_clarification']['speaker_reference']['name'])


if __name__=='__main__':
    unittest.main()
