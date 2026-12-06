import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_v5_prediction_binding import ROOT, verify


class BindingTests(unittest.TestCase):
    def test_recorded_local_snapshots_replay_and_tamper_fails(self):
        source = ROOT/'state/language_understanding/help_role_token_v5_run01'
        cases = ROOT/'state/language_understanding/single_help_trial02/cases.json'
        if not source.is_dir() or not cases.is_file():
            self.skipTest('optional local trial artifacts absent')
        self.assertTrue(verify()['stages']['final']['matches_recorded_predictions'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/'state/language_understanding/help_role_token_v5_run01'
            dest.mkdir(parents=True)
            target_cases = root/'state/language_understanding/single_help_trial02/cases.json'
            target_cases.parent.mkdir(parents=True)
            shutil.copyfile(cases,target_cases)
            for stage in ('initial','final'):
                (dest/('V5-Joint_'+stage+'.npz')).symlink_to(source/('V5-Joint_'+stage+'.npz'))
            report = json.loads((source/'result.json').read_text())
            report['conditions'][1]['training']['after']['development']['predictions'][0]['helper'] = None
            (dest/'result.json').write_text(json.dumps(report))
            self.assertFalse(verify(root)['stages']['final']['matches_recorded_predictions'])
            report['conditions'][1]['snapshots']['initial']['sha256'] = '0'*64
            (dest/'result.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'snapshot hash'):
                verify(root)


if __name__=='__main__':
    unittest.main()
