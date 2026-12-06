"""Local first-order gradient diagnostics, never a proof of training causality."""
import math
import numpy as np


def gradient_relation(first, second, keys):
    keys=tuple(keys)
    if not keys or any(k not in first or k not in second for k in keys):
        raise ValueError('nonempty matching parameter keys required')
    dot=aa=bb=0.0
    for key in keys:
        a,b=np.asarray(first[key]),np.asarray(second[key])
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('invalid or nonfinite gradient')
        dot+=float(np.sum(a*b));aa+=float(np.sum(a*a));bb+=float(np.sum(b*b))
    if not all(math.isfinite(x) for x in (dot,aa,bb)):
        raise ValueError('nonfinite gradient product')
    return {'cosine':None if aa==0 or bb==0 else dot/math.sqrt(aa*bb),
            'dot':dot,'first_norm':math.sqrt(aa),'second_norm':math.sqrt(bb)}


def shared_keys(params):
    return tuple(k for k in params if k=='embedding' or k.startswith(('f_','b_')))
