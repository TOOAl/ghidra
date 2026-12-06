"""Generic cross-text component products; no role/name parsing or matching rule."""
import json
import numpy as np
from .role_text_learner import RoleTextLearner


class RoleInteractionLearner(RoleTextLearner):
    def __init__(self,vocabulary,bins=8,embedding=8,hidden=48,seed=7,interaction=True,base=None):
        super().__init__(vocabulary,bins,embedding,hidden,seed)
        self.interaction=interaction
        if base is not None:
            if base.vocabulary!=self.vocabulary or base.bins!=bins:
                raise ValueError('incompatible base')
            self.params={k:v.copy() for k,v in base.params.items()}
        extra=bins*bins*embedding
        new=self.rng.normal(0,(2*bins*embedding+extra)**-0.5,(extra,hidden))
        self.params['w']=np.concatenate([self.params['w'],new],axis=0)

    def features(self,x):
        z=x@self.params['embedding']
        cross=z[:,:self.bins,None,:]*z[:,None,self.bins:,:]
        if not self.interaction: cross=np.zeros_like(cross)
        return z,np.concatenate([z.reshape(len(x),-1),cross.reshape(len(x),-1)],axis=1)

    def forward(self,x):
        _,flat=self.features(x)
        h=np.tanh(flat@self.params['w']+self.params['b'])
        logits=h@self.params['out']+self.params['bias'];logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
        return flat,h,p

    def gradients(self,x,y):
        z,flat=self.features(x);_,h,p=self.forward(x)
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean())
        delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
        dh=(delta@self.params['out'].T)*(1-h*h)
        df=dh@self.params['w'].T
        direct=z.shape[1]*z.shape[2]
        dz=df[:,:direct].reshape(z.shape).copy()
        if self.interaction:
            dc=df[:,direct:].reshape(len(x),self.bins,self.bins,z.shape[2])
            dz[:,:self.bins]+=(dc*z[:,None,self.bins:,:]).sum(axis=2)
            dz[:,self.bins:]+=(dc*z[:,:self.bins,None,:]).sum(axis=1)
        return loss,{'out':h.T@delta,'bias':delta.sum(axis=0),'w':flat.T@dh,'b':dh.sum(axis=0),
                     'embedding':np.einsum('nbv,nbe->ve',x,dz)}

    def save(self,path):
        metadata={'type':'role_interaction_v1','vocabulary':self.vocabulary,'bins':self.bins,
                  'interaction':self.interaction,'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(metadata,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['type']!='role_interaction_v1': raise ValueError('unknown type')
            model=cls(m['vocabulary'],m['bins'],d['embedding'].shape[1],d['b'].shape[0],interaction=m['interaction'])
            model.params={k:d[k].copy() for k in model.params}
            model.updates=m['updates'];model.rng.bit_generator.state=m['rng_state']
        return model
