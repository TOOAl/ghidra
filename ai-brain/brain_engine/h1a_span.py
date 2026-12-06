"""Experimental byte BiGRU span/null model. Not integrated into the operating core.

No tokenizer weights, role rules, parsing labels, or interpretation candidates at
inference. Character spans use Python Unicode code points, not grapheme clusters.
"""
import numpy as np


def utf8_view(text, max_bytes):
    if not isinstance(text, str):
        raise ValueError('text must be a string')
    try:
        raw = text.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise ValueError('text must be valid UTF-8 encodable Unicode') from exc
    if len(raw) > max_bytes:
        raise ValueError('byte limit exceeded; no silent truncation')
    boundaries = [0]
    for char in text:
        boundaries.append(boundaries[-1] + len(char.encode('utf-8')))
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int64), boundaries


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


class H1aSpan:
    def __init__(self, seed=0, embedding=32, hidden=64, head=64,
                 max_text_bytes=256, max_question_bytes=128):
        values = (embedding, hidden, head, max_text_bytes, max_question_bytes)
        if any(type(v) is not int or v <= 0 for v in values):
            raise ValueError('dimensions and byte limits must be positive integers')
        self.embedding, self.hidden, self.head = embedding, hidden, head
        self.max_text_bytes, self.max_question_bytes = max_text_bytes, max_question_bytes
        rng = np.random.default_rng(seed)
        self.params = {'embedding': rng.normal(0., .1, (256, embedding))}
        for prefix in ('f', 'b'):
            self.params[prefix + '_w'] = rng.normal(0., .1, (embedding, 3 * hidden))
            self.params[prefix + '_u'] = rng.normal(0., .1, (hidden, 3 * hidden))
            self.params[prefix + '_bias'] = np.zeros(3 * hidden)
        self.params.update(head_w=rng.normal(0., .1, (4 * hidden, head)),
                           head_bias=np.zeros(head),
                           head_out=rng.normal(0., .1, (head, 2)),
                           head_out_bias=np.zeros(2),
                           null_w=rng.normal(0., .1, 2 * hidden),
                           null_bias=np.zeros(1))

    def _gru(self, ids, prefix):
        hsize = self.hidden
        w, u, bias = (self.params[prefix + suffix] for suffix in ('_w', '_u', '_bias'))
        previous = np.zeros(hsize)
        states, cache = [], []
        for index in ids:
            x = self.params['embedding'][index]
            xw = x @ w + bias
            r = sigmoid(xw[:hsize] + previous @ u[:, :hsize])
            z = sigmoid(xw[hsize:2*hsize] + previous @ u[:, hsize:2*hsize])
            n = np.tanh(xw[2*hsize:] + (r * previous) @ u[:, 2*hsize:])
            current = z * previous + (1 - z) * n
            cache.append((int(index), x, previous, r, z, n))
            states.append(current)
            previous = current
        return np.asarray(states).reshape(len(ids), hsize), cache

    def _encode(self, ids):
        forward, fc = self._gru(ids, 'f')
        reverse, bc = self._gru(ids[::-1], 'b')
        return forward, reverse, (fc, bc)

    def forward(self, text, question):
        ids, boundaries = utf8_view(text, self.max_text_bytes)
        qids, _ = utf8_view(question, self.max_question_bytes)
        if not len(qids):
            raise ValueError('question must not be empty')
        f, rev, text_cache = self._encode(ids)
        qf, qr, question_cache = self._encode(qids)
        q = np.concatenate((qf[-1], qr[-1]))
        # Boundary i sees prefix bytes [0,i) and suffix bytes [i,n).
        prefixes = np.vstack((np.zeros((1, self.hidden)), f))
        suffixes = np.vstack((rev[::-1], np.zeros((1, self.hidden))))
        boundary_states = np.concatenate((prefixes, suffixes), axis=1)[boundaries]
        joined = np.concatenate((boundary_states, np.tile(q, (len(boundaries), 1))), axis=1)
        h = np.tanh(joined @ self.params['head_w'] + self.params['head_bias'])
        logits = h @ self.params['head_out'] + self.params['head_out_bias']
        # Enumerate valid code-point spans; no partial UTF-8 bytes or empty spans.
        pairs = [(i, j) for i in range(len(boundaries)) for j in range(i + 1, len(boundaries))]
        scores = np.array([logits[i, 0] + logits[j, 1] for i, j in pairs]
                          + [float(q @ self.params['null_w'] + self.params['null_bias'][0])])
        if not np.isfinite(scores).all():
            raise FloatingPointError('nonfinite span scores')
        shifted = scores - scores.max()
        logp = shifted - np.log(np.exp(shifted).sum())
        cache = dict(ids=ids, qids=qids, boundaries=boundaries, text_cache=text_cache,
                     question_cache=question_cache, joined=joined, h=h, q=q, pairs=pairs)
        return logp, cache

    def predict(self, text, question):
        logp, cache = self.forward(text, question)
        selected = int(logp.argmax())
        if selected == len(cache['pairs']):
            return {'span': None, 'quote': None, 'log_probability': float(logp[selected])}
        start, end = cache['pairs'][selected]
        return {'span': [start, end], 'quote': text[start:end], 'log_probability': float(logp[selected])}

    def _gru_backward(self, cache, state_grad, prefix, grads):
        hsize = self.hidden
        w, u = self.params[prefix + '_w'], self.params[prefix + '_u']
        carry = np.zeros(hsize)
        for i in range(len(cache) - 1, -1, -1):
            index, x, prev, r, z, n = cache[i]
            dh = state_grad[i] + carry
            dz = dh * (prev - n)
            dn = dh * (1 - z)
            carry = dh * z
            an = dn * (1 - n * n)
            drprev = an @ u[:, 2*hsize:].T
            dr = drprev * prev
            carry += drprev * r
            ar = dr * r * (1 - r)
            az = dz * z * (1 - z)
            dxw = np.concatenate((ar, az, an))
            grads[prefix + '_w'] += np.outer(x, dxw)
            grads[prefix + '_bias'] += dxw
            grads[prefix + '_u'][:, :hsize] += np.outer(prev, ar)
            grads[prefix + '_u'][:, hsize:2*hsize] += np.outer(prev, az)
            grads[prefix + '_u'][:, 2*hsize:] += np.outer(r * prev, an)
            carry += ar @ u[:, :hsize].T + az @ u[:, hsize:2*hsize].T
            grads['embedding'][index] += dxw @ w.T

    def loss_grad(self, text, question, target):
        logp, cache = self.forward(text, question)
        if target is None:
            selected = len(cache['pairs'])
        else:
            if (not isinstance(target, (tuple, list)) or len(target) != 2
                    or any(type(i) is not int for i in target) or tuple(target) not in cache['pairs']):
                raise ValueError('target must be a nonempty Unicode character span or None')
            selected = cache['pairs'].index(tuple(target))
        delta = np.exp(logp)
        delta[selected] -= 1
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dlogits = np.zeros((len(cache['boundaries']), 2))
        for weight, (i, j) in zip(delta[:-1], cache['pairs']):
            dlogits[i, 0] += weight
            dlogits[j, 1] += weight
        grads['head_out'] = cache['h'].T @ dlogits
        grads['head_out_bias'] = dlogits.sum(axis=0)
        dh = (dlogits @ self.params['head_out'].T) * (1 - cache['h'] ** 2)
        grads['head_w'] = cache['joined'].T @ dh
        grads['head_bias'] = dh.sum(axis=0)
        djoined = dh @ self.params['head_w'].T
        dboundary = djoined[:, :2*self.hidden]
        dq = djoined[:, 2*self.hidden:].sum(axis=0) + delta[-1] * self.params['null_w']
        grads['null_w'] = delta[-1] * cache['q']
        grads['null_bias'][0] = delta[-1]
        length = len(cache['ids'])
        df, dr = np.zeros((length, self.hidden)), np.zeros((length, self.hidden))
        for i, boundary in enumerate(cache['boundaries']):
            if boundary > 0:
                df[boundary - 1] += dboundary[i, :self.hidden]
            if boundary < length:
                dr[length - 1 - boundary] += dboundary[i, self.hidden:]
        self._gru_backward(cache['text_cache'][0], df, 'f', grads)
        self._gru_backward(cache['text_cache'][1], dr, 'b', grads)
        qlength = len(cache['qids'])
        dqf, dqr = np.zeros((qlength, self.hidden)), np.zeros((qlength, self.hidden))
        dqf[-1], dqr[-1] = dq[:self.hidden], dq[self.hidden:]
        self._gru_backward(cache['question_cache'][0], dqf, 'f', grads)
        self._gru_backward(cache['question_cache'][1], dqr, 'b', grads)
        if not all(np.isfinite(v).all() for v in grads.values()):
            raise FloatingPointError('nonfinite gradients')
        return float(-logp[selected]), grads
