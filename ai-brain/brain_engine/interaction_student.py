"""Learned global interaction versus affine factorization; no symbolic outputs."""
import numpy as np


class InteractionStudent:
    def __init__(self, seed, arm):
        if arm not in ('affine_readout', 'nonlinear_readout'):
            raise ValueError('invalid arm')
        self.arm = arm
        rng = np.random.default_rng(seed)
        self.params = {'token': rng.normal(0, 1 / np.sqrt(5), (5, 32)),
                       'support': rng.normal(0, 1 / 12, (144, 32)), 'b': np.zeros(32),
                       'mix': rng.normal(0, 1 / np.sqrt(32), (32, 32)),
                       'bridge': rng.normal(0, 1 / np.sqrt(224), (224, 64)),
                       'bridge_bias': np.zeros(64),
                       'out': rng.normal(0, 1 / 8, (64, 36)), 'bias': np.zeros(36)}

    def _forward(self, x):
        support = x[:, :144]
        tokens = x[:, 144:].reshape(-1, 7, 5)
        mask = 1 - tokens[:, :, 4:5]
        p = self.params
        raw = np.tanh(tokens @ p['token'] + (support @ p['support'])[:, None, :] + p['b'])
        h = raw * mask
        zraw = np.tanh(h + h @ p['mix'])
        flat = (zraw * mask).reshape(len(x), 224)
        bridge = flat @ p['bridge'] + p['bridge_bias']
        middle = np.tanh(bridge) if self.arm == 'nonlinear_readout' else bridge
        logits = (middle @ p['out'] + p['bias']).reshape(-1, 12, 3)
        shifted = logits - logits.max(axis=2, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
        return logp, (support, tokens, mask, raw, h, zraw, flat, middle)

    def forward(self, x):
        return None, self._forward(x)[0]

    def loss_grad(self, x, y):
        logp, (support, tokens, mask, raw, h, zraw, flat, middle) = self._forward(x)
        n = len(x)
        loss = -logp[np.arange(n)[:, None], np.arange(12), y].mean()
        d = np.exp(logp)
        d[np.arange(n)[:, None], np.arange(12), y] -= 1
        d = d.reshape(n, 36) / (n * 12)
        dm = d @ self.params['out'].T
        db = dm * (1 - middle * middle) if self.arm == 'nonlinear_readout' else dm
        dz = (db @ self.params['bridge'].T).reshape(n, 7, 32) * mask * (1 - zraw * zraw)
        dh = dz + dz @ self.params['mix'].T
        dr = dh * mask * (1 - raw * raw)
        grads = {'out': middle.T @ d, 'bias': d.sum(axis=0),
                 'bridge': flat.T @ db, 'bridge_bias': db.sum(axis=0),
                 'mix': h.reshape(-1, 32).T @ dz.reshape(-1, 32),
                 'token': tokens.reshape(-1, 5).T @ dr.reshape(-1, 32),
                 'support': support.T @ dr.sum(axis=1), 'b': dr.sum(axis=(0, 1))}
        return float(loss), grads

    def save(self, path):
        np.savez(path, **self.params)
