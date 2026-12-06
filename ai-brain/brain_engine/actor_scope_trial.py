"""Experimental learned scope-aware actor ranker; conditioned on a GIVEN trigger.

A small morphology feature is NOT a Korean parser or a world-fact verifier.
"""
import numpy as np
from .language_event_actor_link import ActorLinkStudent,candidates,pair_features


def scope_features(words,candidate,trigger):
    base=pair_features(words,candidate,trigger)
    following=words[candidate+1:trigger]
    # A candidate directly before a nominalized/reported predicate may belong
    # to the inner event, not the final matrix predicate. Token pattern is weak.
    embedded_next=(bool(following) and
                   any(following[0].endswith(s) for s in ('다는','다고','했다는','했다고')))
    return np.r_[base,float(embedded_next)]


class ScopeActorStudent(ActorLinkStudent):
    def __init__(self):
        super().__init__()
        self.weights=np.zeros(7,dtype=np.float64)

    def fit(self,rows,updates=400,rate=1.):
        if not isinstance(rows,list) or not 1<=len(rows)<=100 or not 0<updates<=500:
            raise ValueError('bounded authored training required')
        groups=[]
        for r in rows:
            words=r['text'].split();trigger=r['help_index'];actor=r['actor_index']
            if (type(trigger) is not int or type(actor) is not int or
                    not 0<=actor<trigger<len(words) or actor not in candidates(words,trigger)):
                raise ValueError('invalid actor label')
            positions=candidates(words,trigger)
            groups.append((np.stack([scope_features(words,i,trigger) for i in positions]),positions.index(actor)))
        for _ in range(updates):
            gradient=np.zeros_like(self.weights)
            for x,target in groups:
                logits=x@self.weights;exp=np.exp(logits-logits.max());prob=exp/exp.sum()
                prob[target]-=1;gradient+=x.T@prob
            self.weights-=rate*gradient/len(groups)
        if not np.isfinite(self.weights).all():raise FloatingPointError('nonfinite weights')
        self.updates=updates

    def predict(self,text,help_index):
        def held(reason):return {'status':'held','actor_index':None,'actual_person':None,
                                 'actual_help_occurred':None,'reason':reason}
        words=text.split() if isinstance(text,str) else []
        if self.updates<=0 or len(words)>24 or type(help_index) is not int or not 0<=help_index<len(words):
            return held('untrained_or_missing_trigger')
        positions=candidates(words,help_index)
        if not positions:return held('no_candidate')
        x=np.stack([scope_features(words,i,help_index) for i in positions])
        logits=x@self.weights;exp=np.exp(logits-logits.max());prob=exp/exp.sum()
        top=int(prob.argmax())
        if prob[top]<.5:return held('unresolved')
        return {'status':'linked_surface','actor_index':positions[top],
                'actual_person':None,'actual_help_occurred':None,'reason':None}
