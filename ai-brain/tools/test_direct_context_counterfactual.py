#!/usr/bin/env python3
import unittest
from audit_direct_context_counterfactual import audit


class DirectContextCounterfactualTests(unittest.TestCase):
    def test_roles_provenance_and_world_fact_are_separate(self):
        result=audit()
        self.assertFalse(result['model_installed'])
        self.assertEqual(result['total'],14)
        for text,original,swapped in (
                ('내가 동생을 도왔다.','하린','준호'),
                ('네가 동생을 도왔다.','준호','하린')):
            group={x['change']:x for x in result['rows'] if x['utterance']==text}
            self.assertEqual((group['original']['status'],group['original']['referent']),('answered',original))
            self.assertEqual((group['swapped_names']['status'],group['swapped_names']['referent']),('answered',swapped))
            for change in ('quoted','unknown','conflicting_speaker'):
                self.assertEqual(group[change]['status'],'held')
            for change in ('world_claim_true','world_claim_false'):
                self.assertEqual(group[change]['referent'],original)
            for entry in group.values():
                self.assertIsNone(entry['world_occurrence_output'])


if __name__=='__main__':unittest.main()
