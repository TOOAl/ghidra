"""Scratch learned sentence relevance. No semantic role rules in inference."""
import hashlib
import numpy as np


def features(text, width=128):
    text = ''.join(text.split())
    vector = np.zeros(width)
    for n in (1, 2):
        for i in range(len(text) - n + 1):
            gram = text[i:i+n].encode('utf-8')
            index = int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), 'little') % width
            vector[index] += 1
    return vector / max(1., np.linalg.norm(vector))


class QuestionFocusLearner:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.params = {'sentence': rng.normal(0, .1, (128, 64)),
                       'question': rng.normal(0, .1, (128, 64)),
                       'b': np.zeros(64), 'out': rng.normal(0, .1, 64)}

    def forward(self, sentences, questions):
        p = self.params
        hidden = np.tanh(sentences @ p['sentence'] + (questions @ p['question'])[:, None, :] + p['b'])
        logits = hidden @ p['out']
        shifted = logits - logits.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return hidden, logp

    def loss_grad(self, sentences, questions, targets):
        h, logp = self.forward(sentences, questions)
        n = len(targets)
        loss = -logp[np.arange(n), targets].mean()
        delta = np.exp(logp)
        delta[np.arange(n), targets] -= 1
        delta /= n
        dh = delta[:, :, None] * self.params['out'] * (1 - h * h)
        return float(loss), {'sentence': sentences.reshape(-1, 128).T @ dh.reshape(-1, 64),
                             'question': questions.T @ dh.sum(axis=1),
                             'b': dh.sum(axis=(0, 1)),
                             'out': np.sum(h * delta[:, :, None], axis=(0, 1))}

    def select(self, sentences, question):
        """Return an index into raw supplied sentences; never accepts role labels."""
        sf = np.array([[features(s) for s in sentences]])
        qf = np.array([features(question)])
        return int(self.forward(sf, qf)[1].argmax(axis=1)[0])

    def save(self, path):
        np.savez(path, **self.params)
