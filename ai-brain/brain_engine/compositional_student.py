"""Learned toy seq-output MLP. Inference never calls the grammar evaluator."""
import numpy as np

VOCAB = {'a': 0, 'b': 1, 'repeat': 2, 'pair': 3, 'PAD': 4}
OUTPUT = {'X': 0, 'Y': 1}
LENGTH = 12


def prefix(tree):
    if tree[0] == 'atom':
        return [tree[1]]
    return [tree[0]] + [token for child in tree[1:] for token in prefix(child)]


def encode(support_outputs, query):
    if len(support_outputs) != 4:
        raise ValueError('four fixed support slots required')
    support = np.full((4, LENGTH), 2, dtype=int)
    for i, seq in enumerate(support_outputs):
        if len(seq) > LENGTH:
            raise ValueError('support too long')
        support[i, :len(seq)] = [OUTPUT[x] for x in seq]
    tokens = prefix(query)
    if len(tokens) > 7:
        raise ValueError('query too long')
    query_ids = [VOCAB[x] for x in tokens] + [4] * (7 - len(tokens))
    return np.concatenate((np.eye(3)[support].ravel(), np.eye(5)[query_ids].ravel()))


def target(sequence):
    if len(sequence) > LENGTH:
        raise ValueError('target too long')
    y = np.full(LENGTH, 2, dtype=int)
    y[:len(sequence)] = [OUTPUT[x] for x in sequence]
    return y


class Student:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.params = {'w': rng.normal(0, 1 / np.sqrt(179), (179, 128)),
                       'b': np.zeros(128),
                       'out': rng.normal(0, 1 / np.sqrt(128), (128, LENGTH * 3)),
                       'bias': np.zeros(LENGTH * 3)}

    def forward(self, x):
        h = np.tanh(x @ self.params['w'] + self.params['b'])
        logits = (h @ self.params['out'] + self.params['bias']).reshape(-1, LENGTH, 3)
        shifted = logits - logits.max(axis=2, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
        return h, logp

    def loss_grad(self, x, y):
        h, logp = self.forward(x)
        batch = len(y)
        loss = -logp[np.arange(batch)[:, None], np.arange(LENGTH), y].mean()
        delta = np.exp(logp)
        delta[np.arange(batch)[:, None], np.arange(LENGTH), y] -= 1
        delta = delta.reshape(batch, -1) / (batch * LENGTH)
        dh = (delta @ self.params['out'].T) * (1 - h * h)
        return float(loss), {'w': x.T @ dh, 'b': dh.sum(axis=0),
                             'out': h.T @ delta, 'bias': delta.sum(axis=0)}

    def save(self, path):
        np.savez(path, **self.params)
