import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_situation_evidence import reconcile_situation


class SituationEvidenceTests(unittest.TestCase):
    def test_missing_conflict_and_agreement_are_not_world_verification(self):
        claims=[{'variable':'speaker','value':'민서','source':'message_header'},
                {'variable':'speaker','value':'민서','source':'user_note'},
                {'variable':'condition_met','value':True,'source':'user_note'}]
        result=reconcile_situation(claims)
        self.assertEqual(result['speaker']['value'],'민서')
        self.assertEqual(result['speaker']['status'],'asserted_not_world_verified')
        self.assertEqual(result['actual_help_occurred']['status'],'missing')
        conflict=reconcile_situation(claims+[{'variable':'speaker','value':'지훈',
                                               'source':'other_message'}])
        self.assertEqual(conflict['speaker']['status'],'conflict')
        self.assertIsNone(conflict['speaker']['value'])
        self.assertEqual(conflict['condition_met']['value'],True)
        self.assertEqual(conflict['actual_help_occurred']['status'],'missing')
        quoted=reconcile_situation([{'variable':'utterance_attribution','value':'quoted',
                                     'source':'reporter'}])
        self.assertEqual(quoted['utterance_attribution']['value'],'quoted')
        conflict_attr=reconcile_situation([
            {'variable':'utterance_attribution','value':'direct','source':'a'},
            {'variable':'utterance_attribution','value':'quoted','source':'b'}])
        self.assertEqual(conflict_attr['utterance_attribution']['status'],'conflict')

    def test_invalid_inputs_fail_closed(self):
        for claims in ([{'variable':'utterance_attribution','value':'maybe','source':'note'}],
                       [{'variable':'condition_met','value':1,'source':'note'}],
                       [{'variable':'speaker','value':'민서','source':''}],
                       [{'variable':'unknown','value':'민서','source':'note'}],
                       [{'variable':'speaker','value':'민서','source':'note'},
                        {'variable':'speaker','value':'지훈','source':'note'}]):
            with self.assertRaises(ValueError):reconcile_situation(claims)

if __name__=='__main__':unittest.main()
