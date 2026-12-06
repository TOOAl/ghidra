import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.transfer_audit import audit_transfer


class TransferAuditTests(unittest.TestCase):
    def setUp(self):
        self.train = [{'id':'t', 'text':'정책이 도움이 되었다', 'family':'policy'}]
        self.eval = [{'id':'e1', 'text':'행동이 도움을 주었다', 'family':'action', 'gold':'행동'},
                     {'id':'e2', 'text':'목표가 실현되었다', 'family':'goal', 'gold':'목표'}]

    def test_coverage_and_error_denominators(self):
        r = audit_transfer(self.train, self.eval,
                           [{'id':'e1','answer':'행동'}, {'id':'e2','answer':None}])
        self.assertEqual((r['total'],r['answered'],r['held'],r['wrong_among_answered']), (2,1,1,0))
        self.assertEqual((r['coverage'],r['error_given_answered']), (.5,0))
        self.assertFalse(r['independent_evaluation_proven'])
        self.assertEqual(r['partition_gate'], 'not_blocked')

    def test_same_family_blocked_even_with_different_text(self):
        rows = [dict(self.eval[0], family='policy')]
        r = audit_transfer(self.train, rows, [{'id':'e1','answer':'틀림'}])
        self.assertEqual((r['partition_gate'],r['wrong_among_answered']), ('blocked',1))
        self.assertEqual(r['shared_families'], ['policy'])

    def test_abstain_not_perfect_accuracy(self):
        r = audit_transfer(self.train, self.eval,
                           [{'id':'e1','answer':None}, {'id':'e2','answer':None}])
        self.assertEqual((r['coverage'],r['error_given_answered']), (0,None))

    def test_duplicate_and_missing_predictions_fail(self):
        with self.assertRaises(ValueError):
            audit_transfer(self.train,self.eval,[{'id':'e1','answer':'행동'}]*2)
        with self.assertRaises(ValueError):
            audit_transfer(self.train,self.eval,[])
        with self.assertRaises(ValueError):
            audit_transfer(self.train,[dict(self.eval[0],gold=None)], [{'id':'e1','answer':None}])


if __name__ == '__main__':
    unittest.main()
