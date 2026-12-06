import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_forge_acceptance import load_contract,assess_receipt


CONTRACT=Path(__file__).resolve().parents[1]/'evaluation/language_forge_acceptance_v1.json'
CONTEXT_CONTRACT=CONTRACT.with_name('language_forge_acceptance_v2.json')


class ContractTests(unittest.TestCase):
    def test_missing_evidence_blocks_all_stages(self):
        r=assess_receipt(load_contract(CONTRACT),{})
        self.assertEqual(len(r['stages']),5)
        self.assertTrue(all(s['status']=='blocked' for s in r['stages']))
        self.assertFalse(r['may_install_weights'])

    def test_forged_all_verified_receipts_cannot_install(self):
        c=load_contract(CONTRACT)
        receipts={key:{'status':'verified','reference':'caller statement only'}
                  for stage in c['stages'] for key in stage['required']}
        r=assess_receipt(c,receipts)
        self.assertEqual(r['decision'],'requires_external_audit_and_user_approval')
        self.assertFalse(r['may_install_weights'])
        self.assertFalse(r['semantic_understanding_certified'])

    def test_context_v2_missing_evidence_blocks_install(self):
        c=load_contract(CONTEXT_CONTRACT)
        self.assertEqual(c['schema'],'language_forge_acceptance_v2')
        result=assess_receipt(c,{})
        self.assertEqual(result['unresolved_count'],32)
        self.assertTrue(all(stage['status']=='blocked' for stage in result['stages']))
        self.assertFalse(result['may_install_weights'])
        receipts={key:{'status':'verified','reference':'unreviewed caller assertion'}
                  for stage in c['stages'] for key in stage['required']}
        self.assertEqual(assess_receipt(c,receipts)['decision'],
                         'requires_external_audit_and_user_approval')
        self.assertFalse(assess_receipt(c,receipts)['may_install_weights'])

    def test_context_v2_cannot_silently_remove_context_or_rights_gate(self):
        for criterion in ('situation_variables_claims_and_sources_defined',
                          'training_sources_and_rights_review'):
            c=json.loads(CONTEXT_CONTRACT.read_text())
            c['stages'][0]['required'].remove(criterion)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'contract.json';path.write_text(json.dumps(c))
                with self.assertRaisesRegex(ValueError,'context evidence'):
                    load_contract(path)

    def test_bad_or_unknown_evidence_rejected(self):
        c=load_contract(CONTRACT)
        with self.assertRaises(ValueError):assess_receipt(c,{'unknown':True})
        with self.assertRaises(ValueError):assess_receipt(c,{'task_definition':True})
        with self.assertRaises(ValueError):assess_receipt(c,{'task_definition':{'status':'verified','reference':''}})


if __name__=='__main__':unittest.main()
