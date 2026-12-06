#!/usr/bin/env python3
"""Synthetic accounting fixtures; no CSAT text, official keys or model outputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_external_reading import score


class ScoreTests(unittest.TestCase):
    def setUp(self):
        identity={'year':'synthetic','subject':'test','form':'fixture_not_real_exam'}
        self.inputs={'exam_identity':identity,'items':[{'id':'S1','passage_id':'P1','choices':{str(i):f'합성 보기 {i}' for i in range(1,6)}}]}
        self.keys={'exam_identity':identity,'items':[{'id':'S1','choice':'2'}]}
        self.pred={'exam_identity':identity,'items':[{'id':'S1','choice':'2','response_kind':'model_endpoint_response','explanation':'합성 테스트용 문자열'}]}

    def test_correct_choice_does_not_verify_explanation(self):
        result=score(self.inputs,self.keys,self.pred)
        self.assertEqual(1,result['counts']['correct'])
        self.assertEqual('not_automatically_verified',result['items'][0]['explanation_semantics_review'])

    def test_fallback_is_not_zero_model_accuracy_or_valid_choice(self):
        self.pred['items'][0]['response_kind']='memory_fallback'
        result=score(self.inputs,self.keys,self.pred)
        self.assertEqual(1,result['counts']['not_model_response'])
        self.assertEqual(0,result['valid_choice_response_count'])
        self.assertIsNone(result['correct_fraction_all_items'])

    def test_abstention_invalid_and_missing_separate(self):
        for choice,expected in [(None,'abstained'),('2 또는 3','invalid_choice'),('1','wrong')]:
            self.pred['items'][0]['choice']=choice
            self.assertEqual(1,score(self.inputs,self.keys,self.pred)['counts'][expected])
        self.pred['items']=[]
        self.assertEqual(1,score(self.inputs,self.keys,self.pred)['counts']['missing'])

    def test_form_mismatch_rejected(self):
        self.keys['exam_identity']=dict(self.keys['exam_identity'],form='other')
        with self.assertRaises(ValueError): score(self.inputs,self.keys,self.pred)

    def test_passage_split_leakage_rejected(self):
        self.inputs['passages_used_for_training_or_development']=['P1']
        with self.assertRaises(ValueError): score(self.inputs,self.keys,self.pred)

    def test_duplicates_and_unknown_predictions_rejected(self):
        self.pred['items'].append(deepcopy(self.pred['items'][0]))
        with self.assertRaises(ValueError): score(self.inputs,self.keys,self.pred)
        self.pred['items']=[{'id':'unknown'}]
        with self.assertRaises(ValueError): score(self.inputs,self.keys,self.pred)

    def test_key_not_repaired_and_inputs_unchanged(self):
        before=deepcopy((self.inputs,self.keys,self.pred))
        score(self.inputs,self.keys,self.pred)
        self.assertEqual(before,(self.inputs,self.keys,self.pred))
        self.keys['items'][0]['choice']='6'
        with self.assertRaises(ValueError): score(self.inputs,self.keys,self.pred)


if __name__=='__main__':
    unittest.main()
