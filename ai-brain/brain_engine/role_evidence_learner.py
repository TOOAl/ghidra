"""Three-way character record evidence classifier, not general world truth."""
import json
import numpy as np
from .role_interaction_learner import RoleInteractionLearner


class RoleEvidenceLearner(RoleInteractionLearner):
    def __init__(self,vocabulary,base,seed=7):
        super().__init__(vocabulary,bins=base.bins,embedding=base.params['embedding'].shape[1],
                         hidden=base.params['b'].shape[0],seed=seed,interaction=base.interaction)
        for char,index in self.lookup.items():
            if char in base.lookup: self.params['embedding'][index]=base.params['embedding'][base.lookup[char]]
        for k in ['w','b']: self.params[k]=base.params[k].copy()
        old=base.params['out'];extra=self.rng.normal(0,old.shape[0]**-0.5,(old.shape[0],1))
        self.params['out']=np.concatenate([old[:,[1,0]],extra],axis=1)
        self.params['bias']=np.concatenate([base.params['bias'][[1,0]],np.zeros(1)])

    def gradients(self,x,y):
        z,flat=self.features(x);_,h,p=self.forward(x)
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean())
        delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
        dh=(delta@self.params['out'].T)*(1-h*h);df=dh@self.params['w'].T
        direct=z.shape[1]*z.shape[2];dz=df[:,:direct].reshape(z.shape).copy()
        if self.interaction:
            dc=df[:,direct:].reshape(len(x),self.bins,self.bins,z.shape[2])
            dz[:,:self.bins]+=(dc*z[:,None,self.bins:,:]).sum(axis=2)
            dz[:,self.bins:]+=(dc*z[:,:self.bins,None,:]).sum(axis=1)
        return loss,{'out':h.T@delta,'bias':delta.sum(axis=0),'w':flat.T@dh,'b':dh.sum(axis=0),
                     'embedding':np.einsum('nbv,nbe->ve',x,dz)}

    def measure(self,x,y):
        _,_,p=self.forward(x);pred=p.argmax(axis=1)
        confusion=np.zeros((3,3),dtype=int);np.add.at(confusion,(y,pred),1)
        recalls=[float((pred[y==label]==label).mean()) for label in range(3) if np.any(y==label)]
        return {'accuracy':float((pred==y).mean()),'macro_class_recall':float(np.mean(recalls)),
                'confusion':confusion.tolist(),'cross_entropy':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),
                'predictions':pred.tolist(),'probabilities':p.tolist()}

    def save(self,path):
        m={'type':'role_evidence_v1','vocabulary':self.vocabulary,'bins':self.bins,'interaction':self.interaction,
           'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(m,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        # Instantiate directly from checkpoint shapes; do not require old parent.
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['type']!='role_evidence_v1': raise ValueError('unknown checkpoint')
            obj=cls.__new__(cls);obj.vocabulary=m['vocabulary'];obj.lookup={c:i for i,c in enumerate(obj.vocabulary)}
            obj.bins=m['bins'];obj.interaction=m['interaction'];obj.updates=m['updates']
            obj.rng=np.random.default_rng();obj.rng.bit_generator.state=m['rng_state']
            obj.params={k:d[k].copy() for k in ['embedding','w','b','out','bias']}
        return obj
