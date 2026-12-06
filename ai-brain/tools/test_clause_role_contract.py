import hashlib
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.clause_role_contract import check_clause_role_contract


class ClauseTests(unittest.TestCase):
    def test_result_clause_cannot_be_direct_help_argument(self):
        text = '그가 도왔다면 마을의 다리는 더 빨리 완성되었을 것이다.'
        cut = text.index('마을')
        clauses = [(0, cut), (cut, len(text))]
        p = (text.index('도왔다'), text.index('도왔다')+3)
        s = (text.index('마을'), text.index('다리는')+3)
        def c(kind):
            return dict(kind=kind, span=s, source_sha256=hashlib.sha256(text.encode()).hexdigest())
        out = check_clause_role_contract(text, p, clauses, [c('direct_target'), c('inferred_goal')])
        self.assertEqual(out[0]['status'], 'not_direct_argument_of_help')
        self.assertEqual(out[1]['status'], 'inference_requires_evidence')
        self.assertFalse(out[1]['semantic_entailment_verified'])

    def test_same_clause_only_eligible_not_certified(self):
        text = '마을은 다리를 도왔다.'
        result = check_clause_role_contract(text, (text.index('도왔다'), text.index('도왔다')+3),
            [(0, len(text))], [{'kind': 'direct_target', 'span': (text.index('다리'), text.index('다리')+2),
                               'source_sha256': hashlib.sha256(text.encode()).hexdigest()}])
        self.assertEqual(result[0]['status'], 'eligible_as_direct_argument')
        self.assertFalse(result[0]['semantic_entailment_verified'])

    def test_stale_and_cross_clause_rejected(self):
        text = '그가 도왔다면 마을의 다리는 완성된다.'
        cut = text.index('마을')
        claim = {'kind': 'direct_target', 'span': (cut-1, cut+2),
                 'source_sha256': hashlib.sha256(text.encode()).hexdigest()}
        p = (text.index('도왔다'), text.index('도왔다')+3)
        with self.assertRaises(ValueError):
            check_clause_role_contract(text, p, [(0, cut), (cut, len(text))], [claim])
        claim['span'] = (cut, cut+2)
        claim['source_sha256'] = 'stale'
        with self.assertRaises(ValueError):
            check_clause_role_contract(text, p, [(0, cut), (cut, len(text))], [claim])


if __name__ == '__main__':
    unittest.main()
