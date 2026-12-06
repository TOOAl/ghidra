"""Main-priority Euclidean projection, not a semantic conflict detector.

The guarantee concerns only the provided raw gradient vectors, not Adam's
moment-conditioned step, a finite-step loss, or unseen examples.
"""
import numpy as np


def project_auxiliary(main,auxiliary,keys):
    if not keys:raise ValueError('nonempty shared parameter list required')
    dot=sum(float(np.sum(main[k]*auxiliary[k])) for k in keys)
    norm2=sum(float(np.sum(main[k]*main[k])) for k in keys)
    if not np.isfinite(dot) or not np.isfinite(norm2):raise ValueError('nonfinite gradient geometry')
    coefficient=dot/norm2 if dot<0 and norm2>0 else 0.
    projected={k:auxiliary[k]-coefficient*main[k] for k in keys}
    after=sum(float(np.sum(main[k]*projected[k])) for k in keys)
    return projected,{'before_dot':dot,'after_dot':after,'main_norm_squared':norm2,'projection_applied':coefficient!=0.,'coefficient':coefficient}
