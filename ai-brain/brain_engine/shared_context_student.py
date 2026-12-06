"""Independent learned token-sharing probe; no grammar evaluation at inference."""
import numpy as np


class SharedContextStudent:
    def __init__(self, seed, arm):
        if arm not in ('shared_local', 'shared_mean_context'):
            raise ValueError('unknown arm')
        self.arm = arm
        rng = np.random.default_rng(seed)
        self.params = {'token': rng.normal(0, 1 / np.sqrt(5), (5, 32)),
                       'support': rng.normal(0, 1 / 12, (144, 32)),
                       'b': np.zeros(32),
                       'mix': rng.normal(0, 1 / np.sqrt(32), (32, 32)),
                       'out': rng.normal(0, 1 / np.sqrt(224), (224, 36)),
                       'bias': np.zeros(36)}

    def _forward(self, x):
        support = x[:, :144]
        tokens = x[:, 144:].reshape(-1, 7, 5)
        mask = (1 - tokens[:, :, 4:5])
        count = mask.sum(axis=1, keepdims=True)
        if np.any(count == 0):
            raise ValueError('empty query')
        p = self.params
        raw = np.tanh(tokens @ p['token'] + (support @ p['support'])[:, None, :] + p['b'])
        h = raw * mask
        source = h if self.arm == 'shared_local' else np.broadcast_to(h.sum(axis=1, keepdims=True) / count, h.shape)
        zraw = np.tanh(h + source @ p['mix'])
        z = zraw * mask
        flat = z.reshape(len(x), -1)
        logits = (flat @ p['out'] + p['bias']).reshape(-1, 12, 3)
        shifted = logits - logits.max(axis=2, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
        return logp, (support, tokens, mask, count, raw, h, source, zraw, flat)

    def forward(self, x):
        logp, _ = self._forward(x)
        return None, logp

    def loss_grad(self, x, y):
        logp, (support, tokens, mask, count, raw, h, source, zraw, flat) = self._forward(x)
        n = len(x)
        loss = -logp[np.arange(n)[:, None], np.arange(12), y].mean()
        d = np.exp(logp)
        d[np.arange(n)[:, None], np.arange(12), y] -= 1
        d = d.reshape(n, 36) / (n * 12)
        da = (d @ self.params['out'].T).reshape(n, 7, 32) * mask * (1 - zraw * zraw)
        ds = da @ self.params['mix'].T
        dh = da + (ds if self.arm == 'shared_local' else np.broadcast_to(ds.sum(axis=1, keepdims=True) / count, h.shape) * mask)
        dr = dh * mask * (1 - raw * raw)
        grads = {'out': flat.T @ d, 'bias': d.sum(axis=0),
                 'mix': source.reshape(-1, 32).T @ da.reshape(-1, 32),
                 'token': tokens.reshape(-1, 5).T @ dr.reshape(-1, 32),
                 'support': support.T @ dr.sum(axis=1), 'b': dr.sum(axis=(0, 1))}
        return float(loss), grads

    def save(self, path):
        np.savez(path, **self.params)
