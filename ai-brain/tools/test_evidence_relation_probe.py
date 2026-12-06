#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.evidence_relation_probe import EvidenceRelationProbe
H=('help','보라','다희');D=('open','문');X=('unrelated',)


class EvidenceRelationTests(unittest.TestCase):
    def test_condition_roles_do_not_establish_occurrence(self):
        p=EvidenceRelationProbe();p.add_rule('conditional',H,D)
        self.assertEqual(H[1:3],('보라','다희')) # caller annotation, not extraction
        self.assertEqual(p.query(H)['status'],'unknown')
        self.assertEqual(p.query(D)['status'],'unknown')

    def test_consequent_cannot_establish_antecedent(self):
        p=EvidenceRelationProbe();p.add_rule('conditional',H,D);p.add_fact('door',D)
        self.assertEqual(p.query(H)['status'],'unknown')
        self.assertEqual(p.query(D)['positive_witness'],['door'])

    def test_new_support_conflict_and_retraction_recompute(self):
        p=EvidenceRelationProbe();p.add_rule('conditional',H,D)
        p.add_fact('yes',H);before=p.query(D)
        self.assertEqual(before['positive_witness'],['conditional','yes'])
        p.add_fact('no',H,False)
        self.assertEqual(p.query(H)['status'],'both')
        self.assertEqual(p.query(X)['status'],'unknown')
        p.retract('yes')
        self.assertEqual(p.query(H)['status'],'refuted')
        self.assertEqual(p.query(D)['status'],'unknown')
        self.assertEqual(before['status'],'supported')
        self.assertEqual(len(p.history()),4)

    def test_negative_is_not_unknown_or_contraposition(self):
        p=EvidenceRelationProbe();p.add_rule('conditional',H,D);p.add_fact('closed',D,False)
        self.assertEqual(p.query(D)['status'],'refuted')
        self.assertEqual(p.query(H)['status'],'unknown')

    def test_chain_cycle_and_other_subject_do_not_leak(self):
        p=EvidenceRelationProbe();p.add_rule('r1',H,D);p.add_rule('r2',D,H)
        self.assertEqual(p.query(H)['status'],'unknown')
        p.add_fact('other',('help','다희','보라'))
        self.assertEqual(p.query(H)['status'],'unknown')
        p.add_fact('seed',H)
        self.assertEqual(p.query(D)['status'],'supported')
        p.retract('seed');self.assertEqual(p.query(D)['status'],'unknown')

    def test_multiple_supports_survive_one_retraction(self):
        p=EvidenceRelationProbe();p.add_rule('r',H,D);p.add_fact('h1',H);p.add_fact('h2',H)
        p.retract('h1')
        self.assertEqual(p.query(D)['positive_witness'],['h2','r'])
        history=p.history();history[0]['record']['premise']=X
        self.assertEqual(p.history()[0]['record']['premise'],H)

    def test_invalid_input_does_not_mutate_state(self):
        p=EvidenceRelationProbe()
        for atom in ['help',(),('help','')]:
            with self.assertRaises(ValueError):p.add_fact('bad',atom)
        with self.assertRaises(ValueError):p.add_fact('bad',H,1)
        self.assertEqual(p.history(),[])
        p.add_fact('id',H);p.retract('id');n=len(p.history())
        with self.assertRaises(ValueError):p.add_fact('id',H)
        with self.assertRaises(ValueError):p.retract('id')
        self.assertEqual(len(p.history()),n)
        self.assertFalse(p.query(H)['world_truth_verified'])
        self.assertFalse(p.query(H)['learned_understanding_demonstrated'])


if __name__=='__main__':unittest.main()
