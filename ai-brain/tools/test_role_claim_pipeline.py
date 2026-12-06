import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.apply_role_claim_ledger import apply_ledger
from brain_engine.role_claim_pipeline import apply_role_claims

SOURCE = Path(__file__).resolve().parents[1] / 'research/role_span_review/CLAIM_LEDGER_THREE_SENTENCES.json'


class RoleClaimPipelineTests(unittest.TestCase):
    def test_received_answers_keep_cross_clause_goal_distinct(self):
        results = apply_ledger(SOURCE)
        self.assertEqual(len(results), 3)
        third = results['S3']
        self.assertTrue(third['disagreement_retained'])
        self.assertIsNone(third['records'][0]['direct_argument'])
        self.assertIsNone(third['records'][1]['direct_argument'])
        self.assertEqual(third['records'][1]['inferred_goal']['status'], 'inference_requires_evidence')
        self.assertFalse(third['gold_certified'])

    def test_same_result_clause_not_promoted_to_direct_object(self):
        case = json.loads(SOURCE.read_text())['sentences'][2]
        text = case['text']
        p = text.index('도왔다')
        cut = text.index('마을의 다리는')
        r = apply_role_claims(text, [p, p+3], [[0,cut],[cut,len(text)]],
            [{'id':'fixture', 'direct_argument_surface':'마을의 다리는','outcome_goal_surface':None}])
        self.assertEqual(r['records'][0]['direct_argument']['status'], 'not_direct_argument_of_help')

    def test_both_fields_required(self):
        with self.assertRaises(ValueError):
            apply_role_claims('마을은 다리를 도왔다', [7, 10], [[0, 10]],
                              [{'id':'test','direct_argument_surface':'다리를'}])


if __name__ == '__main__':
    unittest.main()
