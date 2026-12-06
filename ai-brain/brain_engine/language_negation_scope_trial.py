"""Isolated authored development comparison of token vs right-neighbor evidence."""
import numpy as np
from .language_situation_pointer import TokenEvidenceStudent, CLASSES
from .language_situation_student import features


class RightNeighborEvidenceStudent(TokenEvidenceStudent):
    def __init__(self, source_student, use_neighbor):
        super().__init__(source_student)
        self.use_neighbor=bool(use_neighbor)

    def token_features(self, words, index):
        base=features(words[index],self.source.size)
        if not self.use_neighbor:
            return base
        nxt=words[index+1] if index+1<len(words) else '<END>'
        # Same parameter dimension in both conditions; prefix prevents a token
        # feature from being mistaken for a neighbor feature. Hash collisions remain.
        neighbor=features('NEXT:'+nxt,self.source.size)
        return (base+neighbor)/2

    def fit(self,rows,updates=400,rate=3.):
        if not isinstance(rows,list) or not rows or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded training required')
        xs=[];ys=[]
        for row in rows:
            words=row['utterance'].split()
            if not 3<=len(words)<=24 or row['slot'] not in CLASSES[:2]:
                raise ValueError('invalid authored row')
            positive=[i for i,w in enumerate(words) if w==row['evidence']]
            if len(positive)!=1:
                raise ValueError('exactly one evidence token required')
            for i in range(len(words)):
                xs.append(self.token_features(words,i))
                ys.append(CLASSES.index(row['slot']) if i==positive[0] else 2)
        x=np.stack(xs);y=np.array(ys)
        for _ in range(updates):
            logits=x@self.weights+self.bias
            scores=np.exp(logits-logits.max(axis=1,keepdims=True))
            probs=scores/scores.sum(axis=1,keepdims=True)
            probs[np.arange(len(y)),y]-=1.
            self.weights-=rate*x.T@probs/len(y)
            self.bias-=rate*probs.mean(axis=0)
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise FloatingPointError('nonfinite trial parameters')
        self.updates+=updates

    def predict(self,utterance,claims):
        # Parent owns attribution, source reconciliation, and world-event guard.
        return super().predict(utterance,claims)

    def _token_vector(self,words,i):
        return self.token_features(words,i)
