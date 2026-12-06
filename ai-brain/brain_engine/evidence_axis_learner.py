"""Compare evidence-bit objectives, not a logical oracle or a truth verifier."""
import copy,json
import numpy as np
from .record_set_learner import RecordSetLearner

# Same class ordering as typed_evidence.STATES; these are targets, never inputs.
BITS=np.array([[1.,0.],[0.,1.],[0.,0.],[1.,1.]])


def logsumexp(x):
    maximum=x.max(axis=1,keepdims=True)
    return maximum[:,0]+np.log(np.exp(x-maximum).sum(axis=1))


class EvidenceAxisLearner(RecordSetLearner):
    def __init__(self,base,objective):
        if objective not in ('four_ce','four_plus_bits','two_axes'):raise ValueError('unknown objective')
        self.__dict__=copy.deepcopy(base.__dict__);self.objective=objective
        outputs=2 if objective=='two_axes' else 4
        self.params['out']=np.zeros((base.params['out'].shape[0],outputs))
        self.params['bias']=np.zeros(outputs)
        self.pooling='minmax'

    def cache(self,x):
        values=list(super().cache(x))
        if self.objective=='two_axes':
            logits=values[-2]@self.params['out']+self.params['bias']
            bit=np.exp(-np.logaddexp(0,-logits));s,r=bit.T
            values[-1]=np.stack([s*(1-r),(1-s)*r,(1-s)*(1-r),s*r],axis=1)
        return tuple(values)

    def loss_delta(self,pooled,p,y):
        logits=pooled@self.params['out']+self.params['bias'];target=BITS[y];n=len(y)
        if self.objective=='two_axes':
            bit=np.exp(-np.logaddexp(0,-logits))
            loss=float((np.logaddexp(0,logits)-target*logits).sum(axis=1).mean())
            return loss,(bit-target)/n
        # Stable four-state CE, even at extreme logits.
        loss=float((logsumexp(logits)-logits[np.arange(n),y]).mean())
        delta=p.copy();delta[np.arange(n),y]-=1;delta/=n
        if self.objective=='four_plus_bits':
            # BCE of marginals. Use within-group softmax for stable derivative.
            for axis in range(2):
                positive=BITS[:,axis]==1;negative=~positive
                lp=logsumexp(logits[:,positive]);ln=logsumexp(logits[:,negative]);odds=lp-ln
                marginal=np.exp(-np.logaddexp(0,-odds));t=target[:,axis]
                loss+=0.5*float((np.logaddexp(0,odds)-t*odds).mean())
                d=0.5*(marginal-t)/n
                delta[:,positive]+=d[:,None]*np.exp(logits[:,positive]-lp[:,None])
                delta[:,negative]-=d[:,None]*np.exp(logits[:,negative]-ln[:,None])
        return loss,delta

    def save(self,path):
        metadata={'type':'evidence_axis_v1','objective':self.objective,'vocabulary':self.vocabulary,'bins':self.bins,'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(metadata,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            m=json.loads(str(data['metadata']))
            if m['type']!='evidence_axis_v1' or m['objective'] not in ('four_ce','four_plus_bits','two_axes'):raise ValueError('unknown axis checkpoint')
            obj=cls.__new__(cls);obj.objective=m['objective'];obj.vocabulary=m['vocabulary'];obj.lookup={c:i for i,c in enumerate(obj.vocabulary)};obj.bins=m['bins'];obj.updates=m['updates'];obj.interaction=True;obj.pooling='minmax'
            obj.rng=np.random.default_rng();obj.rng.bit_generator.state=m['rng_state'];obj.params={k:data[k].copy() for k in ['embedding','w','b','out','bias']}
        return obj
