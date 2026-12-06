#!/usr/bin/env python3
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from validate_h1a_review_packet import load_packet,make_bound_response,validate_bound_response

ROOT=Path(__file__).resolve().parents[1]
PACKETS=[ROOT/'state/language_understanding'/name for name in ['h1a_semantic_review01','h1a_negation_clarification01']]
SCRIPT=ROOT/'tools/validate_h1a_review_packet.py'


class ReviewPacketTests(unittest.TestCase):
    def test_both_packet_types_supported_without_author_key_in_response(self):
        for directory,count in zip(PACKETS,[128,24]):
            envelope=make_bound_response(directory)
            self.assertEqual(set(envelope),{'packet_manifest_sha256','review'})
            result=validate_bound_response(directory,envelope)
            self.assertEqual(result['packet_rows'],count)
            self.assertEqual(result['counts']['pending'],count)
            self.assertFalse(result['semantic_certified']);self.assertFalse(result['training_authorized'])

    def test_wrong_packet_rejected_even_with_shared_ids(self):
        one=make_bound_response(PACKETS[0]);two=make_bound_response(PACKETS[1])
        self.assertEqual(one['review']['responses'][0]['review_id'],two['review']['responses'][0]['review_id'])
        with self.assertRaisesRegex(ValueError,'different packet'):validate_bound_response(PACKETS[1],one)
        two['packet_manifest_sha256']=one['packet_manifest_sha256']
        with self.assertRaises(ValueError):validate_bound_response(PACKETS[1],two)

    def test_modified_prompt_or_template_rejected(self):
        for filename in ['prompts.json','responses_template.json']:
            with tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp)/'packet';shutil.copytree(PACKETS[1],directory)
                with (directory/filename).open('a') as f:f.write(' ')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):load_packet(directory)

    def test_manifest_change_invalidates_previous_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'packet';shutil.copytree(PACKETS[1],directory)
            response=make_bound_response(directory)
            with (directory/'manifest.json').open('a') as f:f.write(' ')
            with self.assertRaisesRegex(ValueError,'different packet'):validate_bound_response(directory,response)

    def test_unsafe_filename_and_symlink_rejected(self):
        for mode in ['path','symlink']:
            with tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp)/'packet';shutil.copytree(PACKETS[1],directory)
                if mode=='path':
                    p=directory/'manifest.json';m=json.loads(p.read_text());m['file_sha256']['../outside']='0'*64
                    p.write_text(json.dumps(m))
                else:
                    p=directory/'prompts.json';p.unlink();p.symlink_to(PACKETS[1]/'prompts.json')
                with self.assertRaises(ValueError):load_packet(directory)

    def test_cli_exclusive_creation_and_failure_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            response=Path(tmp)/'response.json'
            base=[sys.executable,str(SCRIPT),'--packet',str(PACKETS[1])]
            first=subprocess.run(base+['--init-response',str(response)],capture_output=True,text=True)
            self.assertEqual(first.returncode,0,first.stderr)
            before=response.read_bytes()
            second=subprocess.run(base+['--init-response',str(response)],capture_output=True,text=True)
            self.assertEqual(second.returncode,2)
            self.assertEqual(response.read_bytes(),before)
            valid=subprocess.run(base+['--responses',str(response)],capture_output=True,text=True)
            self.assertEqual(valid.returncode,0,valid.stderr)
            self.assertFalse(json.loads(valid.stdout)['complete'])
            invalid=subprocess.run([sys.executable,str(SCRIPT),'--packet',str(PACKETS[0]),'--responses',str(response)],capture_output=True,text=True)
            self.assertEqual(invalid.returncode,2)

    def test_unbound_legacy_responses_rejected_and_no_source_modifications(self):
        for directory in PACKETS:
            files=[p for p in directory.iterdir() if p.is_file()]
            before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            legacy=json.loads((directory/'responses_template.json').read_text())
            with self.assertRaises(ValueError):validate_bound_response(directory,legacy)
            validate_bound_response(directory,make_bound_response(directory))
            self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


if __name__=='__main__':unittest.main()
