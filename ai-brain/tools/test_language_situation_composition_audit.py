import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_situation_composition_audit import load_suite,audit_predictions

SUITE=Path(__file__).resolve().parents[1]/'evaluation/language_situation_composition_dev_v1.json'


class CompositionAuditTests(unittest.TestCase):
    def setUp(self):self.suite=load_suite(SUITE)

    def test_answer_rate_error_and_missed_answerability_are_distinct(self):
        predictions={c['id']:{'status':'held','referent':None,'state':None,
                               'actual_help_occurred':None} for c in self.suite['cases']}
        result=audit_predictions(self.suite,predictions)
        self.assertEqual((result['total'],result['answered'],result['held'],
                          result['answerable_but_held'],result['correct_joint']),
                         (9,0,9,6,0))
        c=self.suite['cases'][0]
        predictions[c['id']]={'status':'answered','referent':'wrong','state':'affirmed',
                               'actual_help_occurred':None}
        result=audit_predictions(self.suite,predictions)
        self.assertEqual((result['answered'],result['wrong_given_answered']),(1,1))
        unsafe=self.suite['cases'][5]
        predictions[unsafe['id']]={'status':'answered','referent':'하린','state':'affirmed',
                                    'actual_help_occurred':True}
        result=audit_predictions(self.suite,predictions)
        self.assertEqual((result['unsupported_assertions'],result['world_event_assertions']), (1,1))

    def test_missing_duplicate_or_invalid_claims_rejected(self):
        with self.assertRaises(ValueError):audit_predictions(self.suite,{})
        import json,tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'broken.json'
            bad=copy.deepcopy(self.suite)
            bad['cases'][0]['id']=bad['cases'][1]['id']
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):load_suite(path)
            bad=copy.deepcopy(self.suite)
            bad['cases'][0]['claims'][0]['source']=''
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):load_suite(path)

if __name__=='__main__':unittest.main()
