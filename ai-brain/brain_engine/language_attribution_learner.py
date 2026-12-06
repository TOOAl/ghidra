"""Isolated authored evidence-status learner, not verified source attribution."""
import numpy as np
from .language_situation_student import features


def ending_features(text, size=512):
    if not isinstance(text,str) or not text.strip():
        raise ValueError('nonempty utterance required')
    return features(text[-18:],size)


class AttributionCueStudent:
    def __init__(self,size=512):
        self.size=size
        self.weights=np.zeros(size,dtype=np.float64)
        self.bias=0.
        self.updates=0

    def fit(self,rows,updates=400,rate=3.):
        if len(rows)!=16 or sum(int(y) for _,y in rows)!=8 or not 0<updates<=500:
            raise ValueError('bounded balanced authored rows required')
        x=np.stack([ending_features(text,self.size) for text,_ in rows])
        y=np.array([float(label) for _,label in rows])
        for _ in range(updates):
            z=np.clip(x@self.weights+self.bias,-50,50)
            error=1/(1+np.exp(-z))-y
            self.weights-=rate*x.T@error/len(y)
            self.bias-=rate*error.mean()
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias):
            raise FloatingPointError('nonfinite attribution learner')
        self.updates=updates

    def report_score(self,text):
        if self.updates==0:raise ValueError('untrained attribution learner')
        z=float(np.clip(ending_features(text,self.size)@self.weights+self.bias,-50,50))
        return 1/(1+np.exp(-z))
