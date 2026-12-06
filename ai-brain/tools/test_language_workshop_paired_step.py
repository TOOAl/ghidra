import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_language_workshop_paired_step import paired_step
from run_help_role_token_v5 import load_v2


class PairedStepTests(unittest.TestCase):
    def test_equal_start_and_batch_no_install(self):
        cases,_=load_v2()
        report=paired_step(cases)
        left,right=report['arms']
        self.assertEqual(len(report['batch_case_ids']),4)
        self.assertEqual(left['initial_sha256'],right['initial_sha256'])
        self.assertEqual(left['before'],right['before'])
        self.assertFalse(report['weights_installed'])
        self.assertEqual((left['contrast_weight'],right['contrast_weight']),(0.,.25))

    def test_optional_checkpoint_receipt_keeps_prediction_counts(self):
        path=Path(__file__).resolve().parents[1]/'state/language_understanding/principle_trials/paired_checkpoint_seed7_v1/result.json'
        if not path.is_file():self.skipTest('checkpoint run not present')
        record=json.loads(path.read_text())
        self.assertEqual(record['status'],'complete')
        self.assertFalse(record['model_installed'])
        base,contrast=record['arms']
        self.assertEqual(base['initial_sha256'],contrast['initial_sha256'])
        for arm in (base,contrast):
            self.assertTrue(arm['reloaded_replay'])
            self.assertEqual([x['step'] for x in arm['checkpoints']],
                             [0,1,10,20,30,40,50,60,70,80])
            self.assertEqual(arm['checkpoints'][-1]['development'],
                             arm['training']['after']['development'])
            self.assertEqual(arm['checkpoints'][-1]['probe'],arm['probe'])
            for checkpoint in arm['checkpoints']:
                counts=checkpoint['development']['counts']['all']
                self.assertEqual((counts['total'],len(checkpoint['development']['predictions'])),(24,24))
                self.assertEqual(checkpoint['probe']['total'],6)

    def test_wrong_training_inventory_rejected(self):
        with self.assertRaises(ValueError):paired_step([])

    def test_optional_local_trajectory_has_same_start_and_replay(self):
        path=Path(__file__).resolve().parents[1]/'state/language_understanding/principle_trials/paired_trajectory_seed7_v1/result.json'
        if not path.is_file():self.skipTest('local trajectory not present')
        record=json.loads(path.read_text())
        self.assertEqual(record['status'],'complete')
        self.assertFalse(record['model_installed'])
        a,b=record['arms']
        self.assertEqual(a['initial_sha256'],b['initial_sha256'])
        self.assertEqual([x['step'] for x in a['anchor_losses']],
                         [0,1,10,20,30,40,50,60,70,80])
        for arm in (a,b):
            self.assertTrue(arm['reloaded_replay'])
            self.assertEqual((arm['training']['updates_completed'],
                              arm['training']['training_text_exposures']),(80,320))

if __name__=='__main__':unittest.main()
