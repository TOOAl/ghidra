import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop_span_rank import span_rank


class RankTests(unittest.TestCase):
    def test_gold_rank_and_null(self):
        class Fake:
            def forward(self,text,question):
                return [-3.,-2.,-1.],{'pairs':[(0,1),(1,2)]}
        result=span_rank(Fake(),'text','question',[1,2])
        self.assertEqual((result['candidate_count'],result['gold_rank']), (3,2))
        self.assertTrue(result['null_selected'])
        self.assertFalse(result['gold_selected'])
        self.assertEqual(result['gold_log_margin_from_top'],-1.)
        with self.assertRaises(ValueError):span_rank(Fake(),'text','question',[0,2])

if __name__=='__main__':unittest.main()
