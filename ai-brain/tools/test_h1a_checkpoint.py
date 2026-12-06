#!/usr/bin/env python3
"""Numerical continuation fixtures, not language training or performance evaluation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.h1a_span import H1aSpan
from brain_engine.gradient_updates import AdamUpdates
from brain_engine.h1a_checkpoint import save_checkpoint, load_checkpoint

STREAM = [('가a', 'q', (0, 1)), ('a나', 'z', None), ('다a', 'q', (1, 2))] * 2
DIGEST = hashlib.sha256(json.dumps(STREAM, ensure_ascii=False).encode()).hexdigest()


class CheckpointTests(unittest.TestCase):
    updates = 0

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='h1a-checkpoint-')
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'checkpoint.npz'

    @classmethod
    def tearDownClass(cls):
        print(f'numeric_fixture_optimizer_updates={cls.updates}; language_training_runs=0')

    def pair(self):
        model = H1aSpan(19, embedding=2, hidden=2, head=3)
        return model, AdamUpdates(model.params, rate=.003, beta1=.8, beta2=.95, epsilon=1e-7)

    def progress(self, cursor=0):
        return dict(stream_sha256=DIGEST, next_example_index=cursor)

    def advance(self, model, optimizer, start, end):
        losses = []
        for text, question, target in STREAM[start:end]:
            loss, gradients = model.loss_grad(text, question, target)
            losses.append(loss)
            optimizer.apply(model.params, gradients)
            type(self).updates += 1
        return losses

    def equal_states(self, a, oa, b, ob):
        self.assertEqual(oa.step, ob.step)
        for key in ('rate', 'beta1', 'beta2', 'epsilon'):
            self.assertEqual(getattr(oa, key), getattr(ob, key))
        for key in a.params:
            np.testing.assert_array_equal(a.params[key], b.params[key])
            np.testing.assert_array_equal(oa.m[key], ob.m[key])
            np.testing.assert_array_equal(oa.v[key], ob.v[key])

    def rewrite(self, mutate):
        with np.load(self.path, allow_pickle=False) as source:
            arrays = {k: source[k].copy() for k in source.files}
        mutate(arrays)
        with open(self.path, 'wb') as stream:
            np.savez(stream, **arrays)

    def mutate_meta(self, callback):
        def change(arrays):
            meta = json.loads(str(arrays['metadata']))
            callback(meta)
            arrays['metadata'] = np.array(json.dumps(meta))
        self.rewrite(change)

    def test_exact_uninterrupted_vs_resumed_updates(self):
        reference, ro = self.pair()
        full_losses = self.advance(reference, ro, 0, 6)
        interrupted, io = self.pair()
        prefix = self.advance(interrupted, io, 0, 3)
        save_checkpoint(self.path, interrupted, io, self.progress(3))
        resumed, so, progress = load_checkpoint(self.path, DIGEST)
        self.equal_states(interrupted, io, resumed, so)
        self.assertEqual(progress, self.progress(3))
        suffix = self.advance(resumed, so, progress['next_example_index'], 6)
        self.assertEqual(prefix + suffix, full_losses)
        self.equal_states(reference, ro, resumed, so)
        np.testing.assert_array_equal(reference.forward('가a', 'q')[0], resumed.forward('가a', 'q')[0])

    def test_initial_state_roundtrip_and_byte_limits(self):
        model, optimizer = self.pair()
        save_checkpoint(self.path, model, optimizer, self.progress())
        other, oo, progress = load_checkpoint(self.path, DIGEST)
        self.equal_states(model, optimizer, other, oo)
        self.assertEqual(other.max_text_bytes, model.max_text_bytes)
        self.assertEqual(other.max_question_bytes, model.max_question_bytes)
        self.assertEqual(progress['next_example_index'], 0)

    def test_resetting_adam_is_not_a_valid_resume(self):
        model, optimizer = self.pair()
        self.advance(model, optimizer, 0, 3)
        save_checkpoint(self.path, model, optimizer, self.progress(3))
        resumed, correct, _ = load_checkpoint(self.path, DIGEST)
        reset_model, _, _ = load_checkpoint(self.path, DIGEST)
        reset = AdamUpdates(reset_model.params, rate=.003, beta1=.8, beta2=.95, epsilon=1e-7)
        self.advance(resumed, correct, 3, 4)
        self.advance(reset_model, reset, 3, 4)
        self.assertTrue(any(not np.array_equal(resumed.params[k], reset_model.params[k]) for k in model.params))

    def test_wrong_stream_source_numpy_and_cursor_rejected(self):
        model, optimizer = self.pair()
        for mutation in ('source', 'numpy', 'cursor', 'version'):
            with self.subTest(mutation=mutation):
                save_checkpoint(self.path, model, optimizer, self.progress())
                if mutation == 'source':
                    self.mutate_meta(lambda m: m['source_sha256'].update({'h1a_span.py': 'changed'}))
                elif mutation == 'numpy':
                    self.mutate_meta(lambda m: m.update(numpy_version='different'))
                elif mutation == 'cursor':
                    self.mutate_meta(lambda m: m['progress'].update(next_example_index=True))
                else:
                    self.mutate_meta(lambda m: m.update(version=999))
                with self.assertRaises(ValueError):
                    load_checkpoint(self.path, DIGEST)
        save_checkpoint(self.path, model, optimizer, self.progress())
        with self.assertRaises(ValueError):
            load_checkpoint(self.path, '0' * 64)

    def test_array_corruption_rejected(self):
        model, optimizer = self.pair()
        for mutation in ('missing', 'shape', 'dtype', 'nan', 'negative_second_moment'):
            with self.subTest(mutation=mutation):
                save_checkpoint(self.path, model, optimizer, self.progress())
                def change(arrays):
                    if mutation == 'missing':
                        arrays.pop('adam_m__null_w')
                    elif mutation == 'shape':
                        arrays['param__null_w'] = np.zeros(1)
                    elif mutation == 'dtype':
                        arrays['param__null_w'] = arrays['param__null_w'].astype(np.float32)
                    elif mutation == 'nan':
                        arrays['param__null_w'][0] = np.nan
                    else:
                        arrays['adam_v__null_w'][0] = -1.
                self.rewrite(change)
                with self.assertRaises(ValueError):
                    load_checkpoint(self.path, DIGEST)

    def test_failed_atomic_replace_preserves_previous_snapshot(self):
        model, optimizer = self.pair()
        save_checkpoint(self.path, model, optimizer, self.progress())
        original = self.path.read_bytes()
        model.params['null_bias'][0] = 7.
        with patch('brain_engine.h1a_checkpoint.os.replace', side_effect=OSError('injected replace failure')):
            with self.assertRaises(OSError):
                save_checkpoint(self.path, model, optimizer, self.progress())
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob('.*.tmp')), [])
        recovered, _, _ = load_checkpoint(self.path, DIGEST)
        self.assertEqual(recovered.params['null_bias'][0], 0.)

    def test_invalid_state_does_not_overwrite_snapshot(self):
        model, optimizer = self.pair()
        save_checkpoint(self.path, model, optimizer, self.progress())
        original = self.path.read_bytes()
        optimizer.beta1 = 1.
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, model, optimizer, self.progress())
        self.assertEqual(self.path.read_bytes(), original)
        optimizer.beta1 = .8
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, model, optimizer, dict(stream_sha256='bad', next_example_index=0))


if __name__ == '__main__':
    unittest.main()
