import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_v5_data_origin import ROOT,audit


class DataOriginAuditTests(unittest.TestCase):
    def test_local_generator_and_mutated_cases(self):
        data=ROOT/'state/language_understanding/single_help_trial02'
        if not (data/'cases.json').is_file():
            self.skipTest('local authored dataset not available')
        observed=audit()
        self.assertTrue(observed['generator_output_matches_parsed_cases'])
        self.assertFalse(observed['promotion_evidence_sufficient'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            target=root/'state/language_understanding/single_help_trial02'
            target.mkdir(parents=True)
            for name in ('manifest.json','cases.json'):
                shutil.copyfile(data/name,target/name)
            source=root/'tools/prepare_single_help_trial_v2.py'
            source.parent.mkdir()
            shutil.copyfile(ROOT/'tools/prepare_single_help_trial_v2.py',source)
            rows=json.loads((target/'cases.json').read_text())
            rows[0]['text']='바뀐 문장'
            (target/'cases.json').write_text(json.dumps(rows,ensure_ascii=False))
            failed=audit(root)
            self.assertFalse(failed['generator_output_matches_parsed_cases'])
            self.assertFalse(failed['cases_sha256_matches'])
            self.assertFalse(failed['promotion_evidence_sufficient'])


if __name__=='__main__':unittest.main()
