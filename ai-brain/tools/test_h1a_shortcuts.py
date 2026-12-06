#!/usr/bin/env python3
import inspect
import json
import unittest
from audit_h1a_shortcuts import SOURCE, audit, majority_bound, predict


class ShortcutTests(unittest.TestCase):
    def test_raw_input_signature(self):
        self.assertEqual(list(inspect.signature(predict).parameters),['text','question'])

    def test_visible_role_and_order_rules(self):
        q='글에 사실로 제시된 도움 사건에서 누가 도움을 주었나요?'
        for text in ['민수가 지수를 도왔다.','지수를 민수가 도왔다.','지수는 민수에게 도움을 받았다.']:
            a,b=predict(text,q)
            self.assertEqual(text[a:b],'민수')
        self.assertIsNone(predict('민수가 지수를 도우면 종이 울린다.',q))
        t='민수가 지수를 도우면 종이 울린다.'
        a,b=predict(t,'글의 조건절에서 도움을 받는 것으로 가정된 사람은 누구인가요?')
        self.assertEqual(t[a:b],'지수')

    def test_same_question_can_have_different_answerability(self):
        rows=[{'q':'same','a':True},{'q':'same','a':False}]
        result=majority_bound(rows,lambda c:c['q'],lambda c:c['a'])
        self.assertEqual(result['correct_upper_bound'],1)
        self.assertEqual(result['mixed_target_inputs'],1)

    def test_observed_template_coverage_does_not_use_metadata(self):
        cases=json.loads(SOURCE.read_text())
        report=audit(cases)
        self.assertFalse(report['evaluation_ready'])
        for result in report['by_split'].values():
            self.assertEqual(result['raw_template_rule']['correct'],28)
            self.assertEqual(result['question_only_answerability_in_sample_bound']['correct_upper_bound'],20)
            self.assertEqual(result['text_only_span_in_sample_bound']['correct_upper_bound'],16)
        raw=[{'text':c['text'],'question':c['question']} for c in cases]
        self.assertEqual([predict(**r) for r in raw],[c['expected_span'] for c in cases])

    def test_paraphrase_counterexample_exposes_template_limit(self):
        # A reviewed-by-author equivalent positive example outside the fixed templates.
        t='민수가 지수를 도와주었다.'
        q='글에 사실로 제시된 도움 사건에서 누가 도움을 주었나요?'
        self.assertIsNone(predict(t,q))
        self.assertEqual(t[0:2],'민수')
        # A parser miss is not a justified semantic NULL.


if __name__=='__main__':unittest.main()
