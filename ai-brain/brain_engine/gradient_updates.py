"""Small NumPy Adam update utility for explicit research comparisons.

State (moments/step) must be preserved to resume Adam; a model-only checkpoint
is insufficient. This utility never reads semantic labels or chooses examples.
"""
import numpy as np


class AdamUpdates:
    def __init__(self,params,rate=0.01,beta1=0.9,beta2=0.999,epsilon=1e-8):
        self.rate=rate;self.beta1=beta1;self.beta2=beta2;self.epsilon=epsilon;self.step=0
        self.m={k:np.zeros_like(v) for k,v in params.items()}
        self.v={k:np.zeros_like(v) for k,v in params.items()}

    def apply(self,params,grads):
        self.step+=1
        for k in params:
            g=grads[k]
            self.m[k]=self.beta1*self.m[k]+(1-self.beta1)*g
            self.v[k]=self.beta2*self.v[k]+(1-self.beta2)*g*g
            mhat=self.m[k]/(1-self.beta1**self.step)
            vhat=self.v[k]/(1-self.beta2**self.step)
            params[k]-=self.rate*mhat/(np.sqrt(vhat)+self.epsilon)

    def save(self,path):
        import json
        meta={'rate':self.rate,'beta1':self.beta1,'beta2':self.beta2,'epsilon':self.epsilon,'step':self.step}
        np.savez(path,metadata=json.dumps(meta),**{'m_'+k:v for k,v in self.m.items()},**{'v_'+k:v for k,v in self.v.items()})

    @classmethod
    def load(cls,path,params):
        import json
        with np.load(path,allow_pickle=False) as d:
            meta=json.loads(str(d['metadata']));step=meta.pop('step')
            obj=cls(params,**meta);obj.step=step
            obj.m={k:d['m_'+k].copy() for k in params}
            obj.v={k:d['v_'+k].copy() for k in params}
        return obj
