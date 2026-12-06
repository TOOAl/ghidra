"""Four-output research extension; raw-character encoder unchanged."""
import json
import numpy as np
from .role_evidence_learner import RoleEvidenceLearner


class MultiEvidenceLearner(RoleEvidenceLearner):
    def __init__(self,vocabulary,base,seed=7):
        self.vocabulary=list(vocabulary);self.lookup={c:i for i,c in enumerate(vocabulary)}
        self.bins=base.bins;self.interaction=base.interaction;self.updates=0
        self.rng=np.random.default_rng(seed)
        embedding=self.rng.normal(0,.1,(len(vocabulary),base.params['embedding'].shape[1]))
        for char,index in self.lookup.items():
            if char in base.lookup: embedding[index]=base.params['embedding'][base.lookup[char]]
        self.params={k:base.params[k].copy() for k in ['w','b']}
        self.params['embedding']=embedding
        self.params['out']=np.concatenate([base.params['out'],self.rng.normal(0,base.params['out'].shape[0]**-.5,(base.params['out'].shape[0],1))],axis=1)
        self.params['bias']=np.concatenate([base.params['bias'],np.zeros(1)])

    def measure(self,x,y):
        _,_,p=self.forward(x);pred=p.argmax(axis=1);cm=np.zeros((4,4),dtype=int)
        np.add.at(cm,(y,pred),1)
        return {'accuracy':float((pred==y).mean()),
                'macro_recall':float(np.mean([(pred[y==c]==c).mean() for c in range(4) if np.any(y==c)])),
                'confusion':cm.tolist(),'cross_entropy':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),
                'predictions':pred.tolist(),'probabilities':p.tolist()}

    def save(self,path):
        metadata={'type':'multi_evidence_v1','vocabulary':self.vocabulary,'bins':self.bins,'interaction':self.interaction,
                  'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(metadata,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['type']!='multi_evidence_v1': raise ValueError('unknown checkpoint type')
            obj=cls.__new__(cls);obj.vocabulary=m['vocabulary'];obj.lookup={c:i for i,c in enumerate(obj.vocabulary)}
            obj.bins=m['bins'];obj.interaction=m['interaction'];obj.updates=m['updates']
            obj.rng=np.random.default_rng();obj.rng.bit_generator.state=m['rng_state']
            obj.params={k:d[k].copy() for k in ['embedding','w','b','out','bias']}
        return obj
