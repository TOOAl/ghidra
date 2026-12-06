#!/usr/bin/env python3
"""Independent NumPy attention arithmetic probe, NOT Gemma execution.

No upstream code or weights imported. A single head of fixed Q/K/V is used;
full models, RoPE, sampling, quantization and learned semantics are excluded.
"""
import unittest
import numpy as np


def attend(q, keys, values, query_positions, key_positions):
    if keys.shape != values.shape or q.shape[1] != keys.shape[1]:
        raise ValueError('incompatible arrays')
    allowed = np.asarray(key_positions)[None, :] <= np.asarray(query_positions)[:, None]
    if not np.all(allowed.any(axis=1)):
        raise ValueError('query has no visible key')
    scores = q @ keys.T / np.sqrt(q.shape[1])
    scores = np.where(allowed, scores, -np.inf)
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ values


def cached(q, k, v, chunks):
    """Only contiguous prefix chunks; completion checked, no silent dropping."""
    if not chunks or any(type(n) is not int or n <= 0 for n in chunks) or sum(chunks) != len(q):
        raise ValueError('chunk sizes must exactly cover sequence')
    outputs = []
    end = 0
    for size in chunks:
        start, end = end, end + size
        outputs.append(attend(q[start:end], k[:end], v[:end],
                              np.arange(start, end), np.arange(end)))
    return np.concatenate(outputs)


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.q, self.k, self.v = [rng.normal(size=(9, 8)) for _ in range(3)]

    def full(self):
        return attend(self.q, self.k, self.v, np.arange(9), np.arange(9))

    def test_partition_does_not_change_attention_result(self):
        for chunks in [[9], [1] * 9, [2, 3, 4], [4, 5]]:
            np.testing.assert_allclose(cached(self.q, self.k, self.v, chunks), self.full(), rtol=1e-12, atol=1e-12)

    def test_future_changes_do_not_change_past_result(self):
        changed = self.v.copy()
        changed[5:] += 100
        out = attend(self.q, self.k, changed, np.arange(9), np.arange(9))
        np.testing.assert_allclose(out[:5], self.full()[:5], rtol=1e-12, atol=1e-12)
        self.assertFalse(np.allclose(out[5:], self.full()[5:]))

    def test_past_evidence_change_can_change_result(self):
        changed = self.v.copy()
        changed[0] += 10
        out = attend(self.q, self.k, changed, np.arange(9), np.arange(9))
        self.assertFalse(np.allclose(out, self.full()))

    def test_incomplete_chunk_schedule_rejected(self):
        for chunks in [[8], [0, 9], [-1, 10], []]:
            with self.assertRaises(ValueError):
                cached(self.q, self.k, self.v, chunks)


if __name__ == '__main__':
    unittest.main()
