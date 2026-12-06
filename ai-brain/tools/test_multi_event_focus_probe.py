#!/usr/bin/env python3
import unittest
from run_multi_event_focus_probe import examples,audit

class FocusProbeTests(unittest.TestCase):
    def test_split_and_counterfactual_question_targets(self):
        rows=examples()
        self.assertEqual((sum(r['split']=='train' for r in rows),
                          sum(r['split']=='development' for r in rows)),(36,12))
        for doc in range(16):
            r=[x for x in rows if x['document']==doc]
            self.assertEqual(len(r),3)
            self.assertEqual(len({x['target'] for x in r}),3)
            self.assertEqual(len({tuple(x['sentences']) for x in r}),1)
            self.assertEqual(r[2]['target'],2)
        self.assertFalse(set(r['sentences'][0] for r in rows if r['split']=='train') &
                         set(r['sentences'][0] for r in rows if r['split']=='development'))

    def test_question_ablation_reports_errors_and_not_world_truth(self):
        result=audit()
        a=result['results']['question_present']['development']
        b=result['results']['question_masked']['development']
        self.assertEqual((a['count'],a['null_correct'],a['false_abstention'],a['answered_wrong']),
                         (12,4,1,0))
        self.assertEqual((b['null_correct'],b['answered_wrong']),(0,8))
        self.assertFalse(result['real_context_understanding'])

if __name__=='__main__':unittest.main()
