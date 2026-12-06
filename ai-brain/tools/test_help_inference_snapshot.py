#!/usr/bin/env python3
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.help_comparison_model import HelpComparisonModel,question_sensitivity
from brain_engine.help_inference_snapshot import save_snapshot,load_snapshot


class SnapshotTests(unittest.TestCase):
    def model(self,route):return HelpComparisonModel(role_heads=route,seed=7,embedding=1,hidden=1,head=1,helper_question='H',recipient_question='R')

    def test_both_routes_roundtrip_weights_questions_and_sensitivity(self):
        for route in ['shared','separate']:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.npz';m=self.model(route)
                # Known perturbation is a fixture, not a learned weight.
                m.params['state_bias'][1]=.25
                save_snapshot(path,m,provenance={'kind':'untrained_roundtrip_fixture'})
                loaded,meta=load_snapshot(path)
                self.assertEqual(m.snapshot_config(),loaded.snapshot_config())
                self.assertEqual(meta['purpose'],'inference_only_not_training_resume')
                for k in m.params:np.testing.assert_array_equal(m.params[k],loaded.params[k])
                self.assertEqual(m.predict_components('ab'),loaded.predict_components('ab'))
                self.assertEqual(question_sensitivity(m,'ab','recipient'),question_sensitivity(loaded,'ab','recipient'))
                self.assertNotIn('optimizer',meta)

    def test_existing_snapshot_not_overwritten_and_no_temporary_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';m=self.model('shared');save_snapshot(path,m,provenance={});before=path.read_bytes()
            with self.assertRaises(FileExistsError):save_snapshot(path,m,provenance={})
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual([p.name for p in Path(tmp).iterdir()],['model.npz'])

    def test_corrupted_arrays_source_and_numpy_rejected(self):
        for mode in ['source','numpy','extra','missing','nan','shape','dtype']:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.npz';save_snapshot(path,self.model('separate'),provenance={})
                with np.load(path,allow_pickle=False) as d:arrays={k:d[k].copy() for k in d.files}
                meta=json.loads(str(arrays['metadata']))
                if mode=='source':meta['source_sha256']={}
                elif mode=='numpy':meta['numpy']='different'
                elif mode=='extra':arrays['unexpected']=np.zeros(1)
                elif mode=='missing':arrays.pop('state_w')
                elif mode=='nan':arrays['state_bias'][0]=np.nan
                elif mode=='shape':arrays['state_w']=np.zeros((99,3))
                else:arrays['state_w']=arrays['state_w'].astype(np.float32)
                arrays['metadata']=np.array(json.dumps(meta));np.savez(path,**arrays)
                with self.assertRaises(ValueError):load_snapshot(path)

    def test_invalid_save_does_not_publish_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.npz';m=self.model('shared');m.params['state_w'][0,0]=np.inf
            with self.assertRaises(ValueError):save_snapshot(path,m,provenance={})
            self.assertFalse(path.exists())


if __name__=='__main__':unittest.main()
