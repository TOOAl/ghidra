#!/usr/bin/env python3
"""Numerical/encoding tests only. No optimizer updates or language-performance tests."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.h1a_span import H1aSpan, utf8_view


class H1aSpanTests(unittest.TestCase):
    def test_unicode_boundaries_no_partial_bytes(self):
        ids, boundaries = utf8_view('가a🙂', 20)
        self.assertEqual(boundaries, [0, 3, 4, 8])
        self.assertEqual(bytes(ids.tolist()).decode('utf-8'), '가a🙂')
        # Code points, not visual grapheme clusters: no normalization is performed.
        _, combining = utf8_view('e\u0301', 10)
        self.assertEqual(combining, [0, 1, 3])

    def test_parameter_count_matches_design_and_dtype_is_explicit(self):
        model = H1aSpan()
        self.assertEqual(sum(p.size for p in model.params.values()), 62147)
        self.assertEqual(sum(p.nbytes for p in model.params.values()), 62147 * 8)
        self.assertTrue(all(p.dtype == np.float64 for p in model.params.values()))

    def test_valid_joint_span_space_and_probabilities(self):
        model = H1aSpan(3, embedding=3, hidden=3, head=4)
        lp, cache = model.forward('가a🙂', '누구?')
        self.assertEqual(cache['pairs'], [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        self.assertEqual(len(lp), 7)
        self.assertAlmostEqual(float(np.exp(lp).sum()), 1.)
        result = model.predict('가a🙂', '누구?')
        if result['span'] is not None:
            start, end = result['span']
            self.assertEqual(result['quote'], '가a🙂'[start:end])
            self.assertGreater(end, start)

    def test_empty_text_has_only_null_and_zero_loss_gradient(self):
        model = H1aSpan(1, embedding=2, hidden=2, head=3)
        lp, cache = model.forward('', 'q')
        self.assertEqual(cache['pairs'], [])
        self.assertEqual(lp.tolist(), [0.])
        self.assertIsNone(model.predict('', 'q')['span'])
        loss, grad = model.loss_grad('', 'q', None)
        self.assertEqual(loss, 0.)
        self.assertTrue(all(np.count_nonzero(g) == 0 for g in grad.values()))

    def test_rejects_invalid_input_and_silent_truncation(self):
        model = H1aSpan(1, embedding=2, hidden=2, head=3, max_text_bytes=3, max_question_bytes=3)
        for text, question in [('가a', 'q'), ('a', '가q'), ('a', ''), (None, 'q'), ('\ud800', 'q')]:
            with self.subTest(text=repr(text), question=question), self.assertRaises(ValueError):
                model.forward(text, question)
        for dim in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                H1aSpan(hidden=dim)

    def test_invalid_target_spans_rejected(self):
        model = H1aSpan(1, embedding=2, hidden=2, head=3)
        for target in ([0, 0], [-1, 1], [0, 4], [True, 1], [0.0, 1], '0:1'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                model.loss_grad('가a', 'q', target)

    def test_seed_reproducibility_and_question_changes_distribution(self):
        a = H1aSpan(7, embedding=3, hidden=3, head=4)
        b = H1aSpan(7, embedding=3, hidden=3, head=4)
        lp, _ = a.forward('가나', '누가?')
        np.testing.assert_array_equal(lp, b.forward('가나', '누가?')[0])
        self.assertFalse(np.array_equal(lp, a.forward('가나', '누구를?')[0]))
        # Sensitivity alone is not evidence of correct question understanding.

    def test_can_retain_global_order_on_previous_feature_collision(self):
        model = H1aSpan(7, embedding=3, hidden=3, head=4)
        a, _ = model.forward('가나가다가', 'q')
        b, _ = model.forward('가다가나가', 'q')
        self.assertFalse(np.array_equal(a, b))
        # Random untrained distinction is only a structural check.

    def test_full_tiny_gradients_for_span_and_null(self):
        text, question = '가a', '나'
        model = H1aSpan(11, embedding=2, hidden=2, head=3)
        used = set(text.encode('utf-8') + question.encode('utf-8'))
        before = {k: v.copy() for k, v in model.params.items()}
        for target in ((0, 1), None):
            loss, grads = model.loss_grad(text, question, target)
            self.assertTrue(np.isfinite(loss))
            for key, value in model.params.items():
                indices = list(np.ndindex(value.shape))
                if key == 'embedding':
                    indices = [i for i in indices if i[0] in used]
                    inactive = [i for i in range(256) if i not in used]
                    np.testing.assert_array_equal(grads[key][inactive], 0.)
                for index in indices:
                    old = value[index]
                    try:
                        value[index] = old + 1e-5
                        plus = model.loss_grad(text, question, target)[0]
                        value[index] = old - 1e-5
                        minus = model.loss_grad(text, question, target)[0]
                    finally:
                        value[index] = old
                    numerical = (plus - minus) / 2e-5
                    np.testing.assert_allclose(grads[key][index], numerical, atol=2e-8, rtol=2e-4,
                                               err_msg=f'{key}{index}, target={target}')
        for key in before:
            np.testing.assert_array_equal(before[key], model.params[key])

    def test_forward_and_gradient_do_not_apply_optimizer_updates(self):
        model = H1aSpan(3, embedding=2, hidden=2, head=3)
        before = {k: v.copy() for k, v in model.params.items()}
        model.forward('가a', 'q')
        model.loss_grad('가a', 'q', (1, 2))
        for key in before:
            np.testing.assert_array_equal(before[key], model.params[key])


if __name__ == '__main__':
    unittest.main()
