"""Conditional surface actor linker, not entity resolution or event factuality."""
import numpy as np


def candidates(words,help_index):
    return [i for i in range(help_index) if len(words[i])>1 and
            words[i].endswith(('가','이'))]


def pair_features(words,candidate,help_index):
    between=words[candidate+1:help_index]
    distance=help_index-candidate
    return np.array([1.,1./distance,float(not any('.' in w for w in between)),
                     float(words[candidate] in ('내가','네가')),
                     float(any('말했다.' in w for w in between)),
                     candidate/max(1,len(words)-1)],dtype=np.float64)


class ActorLinkStudent:
    def __init__(self):
        self.weights=np.zeros(6,dtype=np.float64)
        self.updates=0

    def fit(self,rows,updates=400,rate=1.):
        if not isinstance(rows,list) or len(rows)!=18 or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded authored actor training required')
        groups=[]
        for r in rows:
            words=r['text'].split();trigger=r['help_index'];actor=r['actor_index']
            if (type(trigger) is not int or type(actor) is not int or not 0<=actor<trigger<len(words) or
                    actor not in candidates(words,trigger)):
                raise ValueError('invalid authored actor label')
            positions=candidates(words,trigger)
            x=np.stack([pair_features(words,i,trigger) for i in positions])
            groups.append((x,positions.index(actor)))
        for _ in range(updates):
            gradient=np.zeros_like(self.weights)
            for x,target in groups:
                logits=x@self.weights
                exp=np.exp(logits-logits.max());probs=exp/exp.sum()
                probs[target]-=1.
                gradient+=x.T@probs
            self.weights-=rate*gradient/len(groups)
        if not np.isfinite(self.weights).all():raise FloatingPointError('nonfinite actor weights')
        self.updates=updates

    def predict(self,text,help_index):
        def held(reason):return {'status':'held','actor_index':None,'surface_actor':None,
                                 'actual_person':None,'actual_help_occurred':None,'reason':reason}
        words=text.split() if isinstance(text,str) else []
        if self.updates<=0 or len(words)>24 or type(help_index) is not int or not 0<=help_index<len(words):
            return held('untrained_or_missing_help_trigger')
        positions=candidates(words,help_index)
        if not positions:return held('missing_nominative_candidate')
        x=np.stack([pair_features(words,i,help_index) for i in positions])
        logits=x@self.weights
        exp=np.exp(logits-logits.max());probs=exp/exp.sum()
        index=int(probs.argmax())
        if probs[index]<.5:return held('unresolved_actor_link')
        position=positions[index]
        return {'status':'linked_surface','actor_index':position,
                'surface_actor':words[position],
                'actual_person':None,'actual_help_occurred':None,
                'reason':None,'limitation':'given_help_trigger_author_development'}


def nearest_nominative(text,help_index):
    words=text.split()
    positions=candidates(words,help_index)
    return positions[-1] if positions else None
