#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_condition_benchmark import STATES, split, outcome, tally, scenario, aggregate


class BenchmarkTests(unittest.TestCase):
    def test_every_partition_disjoint_and_complete(self):
        for rotation in range(8):
            initial,pool,test=split(rotation)
            self.assertEqual((2,2,4),(len(initial),len(pool),len(test)))
            self.assertFalse(set(initial)&set(pool) or set(pool)&set(test) or set(initial)&set(test))
            self.assertEqual(set(STATES),set(initial+pool+test))

    def test_abstention_not_counted_as_correct_or_wrong(self):
        result=tally([None,True,False],[True,True,True])
        self.assertEqual((1,1,1,3),(result['correct'],result['wrong'],result['abstained'],result['total']))

    def test_outside_rules_not_relabelled_as_conjunctions(self):
        self.assertTrue(outcome('or_012',(False,False,True)))
        self.assertTrue(outcome('xor_01',(True,False,False)))
        self.assertFalse(outcome('xor_01',(True,True,False)))
        self.assertTrue(outcome('not_0',(False,True,True)))

    def test_all_methods_use_same_test_and_query_budget(self):
        row=scenario('and_01',0,{'steps':10,'rate':0.4})
        self.assertIn(tuple(row['candidate_split_query']),map(tuple,row['query_pool']))
        for result in row['metrics'].values():
            self.assertEqual(4,result['total'])
            self.assertEqual(4,result['correct']+result['wrong']+result['abstained'])

    def test_aggregation_keeps_pure_label_splits_visible(self):
        rows=[scenario('and_none',0,{'steps':10,'rate':0.4}),scenario('xor_01',0,{'steps':10,'rate':0.4})]
        result=aggregate(rows)
        self.assertEqual(2,result['all']['scenarios'])
        self.assertGreaterEqual(result['all']['pure_label_splits'],1)
        self.assertEqual(1,result['outside_symbolic_rule_class']['scenarios'])
        for counts in result['all']['methods'].values():
            self.assertEqual(8,counts['positive_targets']+counts['negative_targets'])

    def test_training_majority_uses_only_labelled_training_data(self):
        row=scenario('and_012',0,{'steps':10,'rate':0.4})
        labels=[item['y'] for item in row['initial']]
        labels.append(outcome('and_012',row['candidate_split_query']))
        self.assertEqual([sum(labels)>len(labels)/2]*4,row['predictions']['training_majority_candidate_split_query'])


if __name__=='__main__':
    unittest.main()
