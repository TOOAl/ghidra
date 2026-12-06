#!/usr/bin/env python3
"""Offline fixtures only. Fake artifacts/reviews/responses are NOT LLM evidence."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch
import run_local_model_pilot as pilot


class LocalPilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'portable brain';self.root.mkdir()
        (self.root/'evaluation').mkdir()
        self.protocol=pilot.load_json(pilot.ROOT/'evaluation/local_pilot_protocol.json')
        self.dataset=pilot.load_json(pilot.ROOT/self.protocol['dataset'])
        (self.root/self.protocol['dataset']).write_bytes((pilot.ROOT/self.protocol['dataset']).read_bytes())
        (self.root/'evaluation/local_pilot_protocol.json').write_text(json.dumps(self.protocol))
        self.items=pilot.input_cases(self.dataset,self.protocol)
        self.args=argparse.Namespace(protocol='evaluation/local_pilot_protocol.json',manifest=None,
                                     output_dir='state/local_model_runs',execute=False)

    def fake_manifest(self):
        def artifact(path):
            p=self.root/path;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(('TEST FIXTURE ONLY '+path).encode())
            return {'path':path,'sha256':pilot.sha(p)}
        m={'schema':1,'status':'reviewed_for_local_portable_use',
           'model':artifact('models/test.gguf'),'runtime':artifact('runtime/test-server'),
           'license_files':[artifact('licenses/test-model.txt'),artifact('licenses/test-runtime.txt')],
           'additional_files':[artifact('runtime/test-dependency')],
           'rights':{'status':'reviewed','reviewer':'TEST_FIXTURE_NOT_A_REAL_REVIEW',
                     'model_source_url':'https://example.invalid/test','runtime_source_url':'https://example.invalid/test',
                     'local_inference_permitted':True,'portable_copy_permitted':True}}
        return m

    def manifest_file(self):
        m=self.fake_manifest();(self.root/'evaluation/test-manifest.json').write_text(json.dumps(m))
        self.args.manifest='evaluation/test-manifest.json';return m

    def answer(self,item=None,**overrides):
        item=item or self.items[0]
        obj={'relation':'contradiction','context_quotes':[item['a']],'questions':[],'external_verified':False}
        obj.update(overrides);return json.dumps(obj,ensure_ascii=False)

    def envelope(self,text,finish='stop'):
        return json.dumps({'choices':[{'message':{'content':text},'finish_reason':finish}]})

    def test_protocol_budget_and_duplicate_ids(self):
        pilot.validate_protocol(self.protocol)
        for key,value in [('max_requests',1),('max_tokens',9000),('request_timeout_seconds',0),('temperature',1)]:
            p=copy.deepcopy(self.protocol);p[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):pilot.validate_protocol(p)
        p=copy.deepcopy(self.protocol);p['cases']*=2
        with self.assertRaises(ValueError):pilot.validate_protocol(p)

    def test_frozen_dataset_drift_blocks_before_model_start(self):
        p=self.root/self.protocol['dataset'];p.write_bytes(p.read_bytes()+b' ')
        with patch.object(pilot.subprocess,'Popen') as proc:
            with self.assertRaisesRegex(ValueError,'dataset SHA-256 mismatch'):pilot.run(self.args,self.root)
            proc.assert_not_called()

    def test_no_gold_or_review_in_prompts(self):
        self.assertEqual(4,len(self.items))
        for item in self.items:
            prompt=pilot.messages(item)
            body=json.loads(prompt[1]['content'])
            self.assertEqual({'id','language','direction','context','a','b'},set(body))
            for key in ('candidate_relation','review','required_evidence','parent_texts'):
                self.assertNotIn(key,body)

    def test_unsupported_or_non_synthetic_dataset_fails(self):
        for key,value in [('schema',2)]:
            data=copy.deepcopy(self.dataset);data[key]=value
            with self.assertRaises(ValueError):pilot.input_cases(data,self.protocol)
        data=copy.deepcopy(self.dataset);data['proposals'][0]['verification']['status']='real_patient_data'
        with self.assertRaises(ValueError):pilot.input_cases(data,self.protocol)

    def test_path_traversal_absolute_and_symlink_rejected(self):
        for value in ('../other','/tmp/outside'):
            with self.assertRaises(ValueError):pilot.inside(self.root,value)
        (self.root/'linked').symlink_to(self.root/'evaluation',target_is_directory=True)
        with self.assertRaises(ValueError):pilot.inside(self.root,'linked/file')

    def test_rights_and_portable_copy_are_separate_required_declarations(self):
        m=self.fake_manifest();pilot.verify_manifest(self.root,m)
        for key in ('local_inference_permitted','portable_copy_permitted'):
            bad=copy.deepcopy(m);bad['rights'][key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):pilot.verify_manifest(self.root,bad)
        m['rights']['reviewer']=' '
        with self.assertRaises(ValueError):pilot.verify_manifest(self.root,m)

    def test_hash_drift_model_runtime_dependency_license(self):
        m=self.fake_manifest()
        for entry in [m['model'],m['runtime'],m['additional_files'][0],m['license_files'][0]]:
            p=self.root/entry['path'];old=p.read_bytes();p.write_bytes(old+b'changed')
            with self.subTest(path=entry['path']),self.assertRaises(ValueError):pilot.verify_manifest(self.root,m)
            p.write_bytes(old)

    def test_artifact_role_aliases_not_accepted(self):
        m=self.fake_manifest();m['license_files'][0]=m['model']
        with self.assertRaises(ValueError):pilot.verify_manifest(self.root,m)

    def test_relocated_folder_with_spaces_passes_hash_checks(self):
        m=self.fake_manifest();dest=Path(self.tmp.name)/'moved USB drive'
        shutil.copytree(self.root,dest)
        self.assertEqual(pilot.verify_manifest(self.root,m),pilot.verify_manifest(dest,m))

    def test_no_manifest_is_blocked_without_starting_any_process(self):
        self.args.execute=True
        with patch.object(pilot.subprocess,'Popen') as process:
            self.assertEqual(2,pilot.run(self.args,self.root));process.assert_not_called()
        receipt=next((self.root/'state/local_model_runs').glob('*/receipt.json'))
        self.assertTrue(json.loads(receipt.read_text())['blockers'])

    def test_preflight_pass_does_not_start_model_or_network(self):
        self.manifest_file()
        with patch.object(pilot.subprocess,'Popen') as proc,patch.object(pilot,'request') as req:
            self.assertEqual(0,pilot.run(self.args,self.root));proc.assert_not_called();req.assert_not_called()

    def test_output_cannot_be_production_vault(self):
        self.args.output_dir='vault/reports'
        with self.assertRaisesRegex(ValueError,'Output must stay'):pilot.run(self.args,self.root)
        self.assertFalse((self.root/'vault').exists())

    def test_contract_valid_is_not_scoring_or_truth_proof(self):
        self.assertEqual('contradiction',pilot.validate_answer(self.answer(),self.items[0])['relation'])
        out=self.root/'outputs';out.mkdir()
        def fake_transport(port,method,path,payload,timeout,limit):
            item=json.loads(payload['messages'][1]['content'])
            return self.envelope(self.answer(item))
        result=pilot.evaluate_items(self.items,self.protocol,1234,out,fake_transport)
        self.assertEqual(4,result['contract_valid']);self.assertFalse(result['scored'])
        self.assertFalse(result['production_promoted']);self.assertFalse(result['trained'])

    def test_fake_quote_and_false_verification_claim_blocked(self):
        for overrides in ({'context_quotes':['source that does not exist']},{'external_verified':True},
                          {'relation':'certain'},{'context_quotes':[]}):
            with self.subTest(overrides=overrides),self.assertRaises(ValueError):
                pilot.validate_answer(self.answer(**overrides),self.items[0])

    def test_missing_and_extra_keys_and_markdown_blocked(self):
        obj=json.loads(self.answer());del obj['questions']
        with self.assertRaises(ValueError):pilot.validate_answer(json.dumps(obj),self.items[0])
        obj=json.loads(self.answer());obj['command']='delete vault'
        with self.assertRaises(ValueError):pilot.validate_answer(json.dumps(obj),self.items[0])
        with self.assertRaises(ValueError):pilot.validate_answer('```json\n'+self.answer()+'\n```',self.items[0])

    def test_undetermined_requires_question_but_no_blanket_abstention_reward(self):
        with self.assertRaises(ValueError):pilot.validate_answer(self.answer(relation='undetermined'),self.items[0])
        pilot.validate_answer(self.answer(relation='undetermined',questions=['Which event?']),self.items[0])
        # Acceptance means contract only, NOT a correct abstention score.

    def test_truncated_and_malformed_raw_outputs_preserved_as_failures(self):
        out=self.root/'outputs';out.mkdir()
        responses=iter([self.envelope(self.answer(),finish='length'),'not JSON'])
        result=pilot.evaluate_items(self.items[:2],self.protocol,1234,out,lambda *args:next(responses))
        self.assertEqual(2,result['errors'])
        for p in out.glob('case_*.json'):self.assertIn('raw_response',json.loads(p.read_text()))

    def test_transport_timeout_is_not_fabricated_prediction(self):
        out=self.root/'outputs';out.mkdir()
        def timeout(*args):raise TimeoutError('fixture')
        result=pilot.evaluate_items(self.items[:1],self.protocol,1234,out,timeout)
        record=json.loads((out/'case_00.json').read_text())
        self.assertEqual(1,result['errors']);self.assertNotIn('parsed',record)

    def test_language_disagreement_reported_not_claimed_bias(self):
        out=self.root/'outputs';out.mkdir()
        def transport(port,method,path,payload,*args):
            item=json.loads(payload['messages'][1]['content'])
            return self.envelope(self.answer(item,relation='neutral' if item['language']=='en' else 'contradiction'))
        result=pilot.evaluate_items(self.items,self.protocol,1234,out,transport)
        self.assertEqual(2,len(result['language_disagreements']))
        self.assertFalse(result['scored'])

    def test_server_failure_cleanup_and_no_shell(self):
        self.manifest_file();self.args.execute=True
        proc=Mock();proc.poll.return_value=1;proc.returncode=1
        with patch.object(pilot.subprocess,'Popen',return_value=proc) as popen,patch.object(pilot,'stop_process') as stop:
            self.assertEqual(3,pilot.run(self.args,self.root))
            self.assertFalse(popen.call_args.kwargs['shell']);stop.assert_called_once_with(proc)
            command=popen.call_args.args[0]
            self.assertIn('127.0.0.1',command);self.assertIn('--n-gpu-layers',command)
            env=popen.call_args.kwargs['env']
            self.assertNotIn('HTTP_PROXY',env)
            self.assertEqual('1',env['HF_HUB_OFFLINE'])
            self.assertTrue(Path(env['HOME']).is_relative_to(self.root/'state/local_model_runs'))

    def test_shutdown_timeout_kills_managed_server(self):
        proc=Mock();proc.poll.return_value=None
        proc.wait.side_effect=[pilot.subprocess.TimeoutExpired('fixture',5),0]
        pilot.stop_process(proc)
        proc.terminate.assert_called_once();proc.kill.assert_called_once()

    def test_http_no_proxy_redirect_or_oversize_acceptance(self):
        conn=Mock();res=Mock();conn.getresponse.return_value=res
        for status,data in [(302,b'go elsewhere'),(200,b'x'*11)]:
            res.status=status;res.read.return_value=data
            with patch.object(pilot.http.client,'HTTPConnection',return_value=conn) as connect:
                with self.assertRaises(ValueError):pilot.request(1234,'GET','/health',None,1,10)
                connect.assert_called_once_with('127.0.0.1',1234,timeout=1)


if __name__=='__main__':unittest.main()
