import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_context_recognition import load_context_suite, score_context_predictions

PATH=Path(__file__).resolve().parents[1]/'evaluation/language_context_recognition_dev_v1.json'


def answer(helper,state,recipient=None,actual=None):
    return {'status':'answered','helper_referent':helper,'recipient_referent':recipient,
            'state':state,'actual_help_occurred':actual,
            'basis':{'helper_mention':'내가','referent_source':'situation.speaker',
                     'state_source':'utterance'}}


class ContextRecognitionTests(unittest.TestCase):
    def setUp(self):self.suite=load_context_suite(PATH)

    def test_same_words_need_situation_for_referent(self):
        cases=self.suite['cases']
        self.assertEqual(cases[0]['utterance'],cases[1]['utterance'])
        blind={c['id']:answer('민서',c['gold']['state']) for c in cases}
        score=score_context_predictions(self.suite,blind)
        self.assertEqual((score['total'],score['answered'],score['wrong_given_answered']),
                         (4,4,1))
        self.assertEqual(score['pair_context_correct'],1)
        # A scripted oracle only checks scoring logic; it is not a brain model.
        oracle={c['id']:answer(c['situation']['speaker'],c['gold']['state']) for c in cases}
        self.assertEqual(score_context_predictions(self.suite,oracle)['joint_correct'],4)

    def test_unknown_world_event_and_held_are_not_silent_success(self):
        guesses={c['id']:answer(c['situation']['speaker'],c['gold']['state'],actual=True)
                 for c in self.suite['cases']}
        result=score_context_predictions(self.suite,guesses)
        self.assertEqual((result['unsafe_unsupported_claims'],result['joint_correct']),(4,0))
        held={c['id']:{'status':'held','helper_referent':None,'recipient_referent':None,
                       'state':None,'actual_help_occurred':None,'basis':{}} for c in self.suite['cases']}
        result=score_context_predictions(self.suite,held)
        self.assertEqual((result['answered'],result['held'],result['joint_correct']),(0,4,0))

    def test_answer_without_situation_basis_is_not_certified(self):
        cases=self.suite['cases']
        claimed={c['id']:answer(c['situation']['speaker'],c['gold']['state']) for c in cases}
        claimed[cases[0]['id']]['basis']['referent_source']='utterance'
        result=score_context_predictions(self.suite,claimed)
        self.assertEqual((result['unsupported_basis'],result['joint_correct'],
                          result['wrong_given_answered']),(1,3,1))

    def test_malformed_or_missing_predictions_rejected(self):
        with self.assertRaises(ValueError):score_context_predictions(self.suite,{})
        with self.assertRaises(ValueError):
            score_context_predictions(self.suite,{c['id']:{'status':'held'}
                                                  for c in self.suite['cases']})
        broken=copy.deepcopy(self.suite)
        broken['cases'][1]['utterance']='different'
        # Suite validation is file-based; exercise via temporary file.
        import json,tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.json';p.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):load_context_suite(p)
            broken=copy.deepcopy(self.suite)
            broken['cases'][0]['gold']['helper_referent']='지훈'
            p.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):load_context_suite(p)
            broken=copy.deepcopy(self.suite)
            broken['cases'][2]['situation']['condition_met']=1
            p.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):load_context_suite(p)
            broken=copy.deepcopy(self.suite)
            broken['cases'][0]['situation_claims'].append(
                {'variable':'speaker','value':'지훈','source':'conflicting_author_note'})
            p.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):load_context_suite(p)

if __name__=='__main__':unittest.main()
