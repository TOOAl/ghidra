#!/usr/bin/env python3
import hashlib
import io
import json
import unittest
import zipfile
from build_attribution_reviewer_bundle import ROOT,bundle_bytes


class ReviewerBundleTests(unittest.TestCase):
    def test_bundle_inventory_integrity_and_no_answer_key(self):
        data=bundle_bytes()
        self.assertEqual(data,(ROOT/'evaluation/attribution_reviewer_bundle_v1.zip').read_bytes())
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertEqual(set(archive.namelist()),{'README.txt','prompts.json','responses_template.json','manifest.json'})
            manifest=json.loads(archive.read('manifest.json'))
            for name,digest in manifest['files_sha256'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),digest)
            prompts=json.loads(archive.read('prompts.json'))
            self.assertEqual(len(prompts['prompts']),10)
            for prompt in prompts['prompts']:
                self.assertEqual(set(prompt),{'review_id','utterance','target_span','question'})
            self.assertFalse(manifest['independence_verified'])
            self.assertFalse(manifest['semantic_certified'])
            self.assertEqual(manifest['response_count'],0)


if __name__=='__main__':unittest.main()
