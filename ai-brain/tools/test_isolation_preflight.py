#!/usr/bin/env python3
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.isolation_preflight import inspect_files


class IsolationPreflightTests(unittest.TestCase):
    def test_integrity_is_not_rights_or_execution_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=b'not a model';(root/'weights.bin').write_bytes(data)
            m={'source_url':'https://example.invalid/model','revision':'some-revision',
               'license_reference':'unverified','files':{'weights.bin':{
                   'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}}}
            result=inspect_files(root,m)
            self.assertTrue(result['integrity_matches_supplied_manifest'])
            for flag in ('publisher_authenticated','license_certified','safe_to_execute','may_install_weights'):
                self.assertFalse(result[flag])
            m['files']['weights.bin']['sha256']='0'*64
            with self.assertRaises(ValueError):inspect_files(root,m)
            m['files']['weights.bin']['sha256']=hashlib.sha256(data).hexdigest()
            (root/'extra.py').write_text('print(1)')
            with self.assertRaises(ValueError):inspect_files(root,m)
            (root/'extra.py').unlink();(root/'weights.bin').unlink()
            (root/'weights.bin').symlink_to('missing')
            with self.assertRaises(ValueError):inspect_files(root,m)


if __name__=='__main__':unittest.main()
