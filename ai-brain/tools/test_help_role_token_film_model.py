#!/usr/bin/env python3
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_role_token_film_model import HelpRoleTokenFilmModel
from brain_engine.help_inference_snapshot import save_snapshot, load_snapshot
from brain_engine.h1a_span import utf8_view


def tiny():
    return HelpRoleTokenFilmModel(seed=7, embedding=1, hidden=1, head=1,
                                  helper_question='HELP', recipient_question='RECEIVE')


class RoleTokenFilmTests(unittest.TestCase):
    def test_role_tokens_are_distinct_but_unknown_prompt_has_no_token(self):
        model = tiny()
        _, helper = model.forward('ab', 'HELP')
        _, recipient = model.forward('ab', 'RECEIVE')
        _, paraphrase = model.forward('ab', 'help')
        self.assertEqual(helper['role_context_index'], 0)
        self.assertEqual(recipient['role_context_index'], 1)
        self.assertIsNone(paraphrase['role_context_index'])
        self.assertGreater(np.linalg.norm(helper['q'] - recipient['q']), 0.1)
        qids, _ = utf8_view('help', model.max_question_bytes)
        qf, qr, _ = model._encode(qids)
        unconditioned = np.concatenate((qf.mean(axis=0), qr.mean(axis=0)))
        np.testing.assert_array_equal(paraphrase['q'], unconditioned)

    def test_role_context_gradients_match_finite_difference(self):
        model = tiny()
        eps = 1e-5
        for question, target in [('HELP', [0, 1]), ('RECEIVE', [1, 2])]:
            loss, grads = model.loss_grad('ab', question, target)
            self.assertTrue(np.isfinite(loss))
            for index in np.ndindex(model.params['role_context'].shape):
                original = model.params['role_context'][index]
                model.params['role_context'][index] = original + eps
                plus = model.loss_grad('ab', question, target)[0]
                model.params['role_context'][index] = original - eps
                minus = model.loss_grad('ab', question, target)[0]
                model.params['role_context'][index] = original
                self.assertAlmostEqual((plus - minus) / (2 * eps),
                                       grads['role_context'][index], delta=2e-8)

    def test_parameter_count_adds_only_two_hidden_width_role_vectors(self):
        model = HelpRoleTokenFilmModel(seed=7)
        self.assertEqual(sum(value.size for value in model.params.values()), 71110)

    def test_role_context_only_receives_gradient_for_matching_prompt(self):
        model = tiny()
        _, helper_grad = model.loss_grad('ab', 'HELP', [0, 1])
        _, recipient_grad = model.loss_grad('ab', 'RECEIVE', [1, 2])
        self.assertGreater(np.linalg.norm(helper_grad['role_context'][0]), 0.0)
        self.assertEqual(np.linalg.norm(helper_grad['role_context'][1]), 0.0)
        self.assertEqual(np.linalg.norm(recipient_grad['role_context'][0]), 0.0)
        self.assertGreater(np.linalg.norm(recipient_grad['role_context'][1]), 0.0)

    def test_snapshot_roundtrip_preserves_role_routing_and_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'role-token.npz'
            model = tiny()
            save_snapshot(path, model, provenance={'kind': 'untrained_test_fixture'})
            loaded, metadata = load_snapshot(path)
            self.assertEqual(metadata['config']['architecture'], 'role_token_meanq_film')
            for key in model.params:
                np.testing.assert_array_equal(model.params[key], loaded.params[key])
            for question in ['HELP', 'RECEIVE', 'help']:
                np.testing.assert_array_equal(model.forward('ab', question)[0],
                                              loaded.forward('ab', question)[0])


if __name__ == '__main__':
    unittest.main()
