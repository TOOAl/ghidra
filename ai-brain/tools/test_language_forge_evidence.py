import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_forge_evidence import review_recorded_trial


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.train = [{'id':'t','text':'민수가 도왔다','family':'training'}]
        self.eval = [{'id':'e','text':'누가 도왔나','family':'evaluation','gold':'영희'}]
        self.old = [{'id':'e','answer':'민수'}]
        self.new = [{'id':'e','answer':'영희'}]

    def test_improved_record_still_blocked_without_independent_proof(self):
        r = review_recorded_trial(self.train,self.eval,self.old,self.new,b'a',b'b')
        self.assertEqual((r['before']['wrong_among_answered'],r['after']['wrong_among_answered']), (1,0))
        self.assertEqual(r['decision']['decision'],'blocked_missing_evidence')
        self.assertFalse(r['independent_validation_proven'])
        self.assertFalse(r['predictions_bound_to_checkpoints'])

    def test_partition_overlap_reported_and_never_promoted(self):
        r = review_recorded_trial(self.train,[dict(self.eval[0],family='training')],
                                  self.old,self.new,b'a',b'b')
        self.assertFalse(r['partition_clean_under_declared_families'])
        self.assertEqual(r['decision']['decision'],'blocked_missing_evidence')

    def test_same_checkpoint_cannot_be_distinct(self):
        r = review_recorded_trial(self.train,self.eval,self.old,self.new,b'a',b'a')
        self.assertIn('distinct_checkpoint_hashes',r['decision']['missing'])

    def test_missing_prediction_rejected(self):
        with self.assertRaises(ValueError):
            review_recorded_trial(self.train,self.eval,self.old,[],b'a',b'b')


if __name__ == '__main__':
    unittest.main()
