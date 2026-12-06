"""Raw-character pair consistency pilot with pooled or positional-bin encoding.

Roles are NOT parsed into features. Labels and single-record semantics come from
an authored generator. Fixed bins retain limited character order, not syntax.
"""
import json
from pathlib import Path
import numpy as np


class RoleTextLearner:
    def __init__(self,vocabulary,bins=8,embedding=8,hidden=48,seed=7,parent_embeddings=None):
        self.vocabulary=list(vocabulary);self.lookup={c:i for i,c in enumerate(vocabulary)}
        self.bins=bins;self.rng=np.random.default_rng(seed);self.updates=0
        size=bins*2*embedding
        self.params={'embedding':self.rng.normal(0,0.1,(len(vocabulary),embedding)),
                     'w':self.rng.normal(0,size**-0.5,(size,hidden)),'b':np.zeros(hidden),
                     'out':self.rng.normal(0,hidden**-0.5,(hidden,2)),'bias':np.zeros(2)}
        if parent_embeddings:
            for char,vector in parent_embeddings.items():
                if char in self.lookup: self.params['embedding'][self.lookup[char]]=vector

    def encode(self,pairs):
        # Each text independently partitioned into equal character-position bins.
        # Bag counts remain exactly equal for any permutation of characters.
        counts=np.zeros((len(pairs),2*self.bins,len(self.vocabulary)))
        for row,pair in enumerate(pairs):
            for side,text in enumerate(pair):
                for pos,char in enumerate(text):
                    bucket=min(self.bins-1,pos*self.bins//len(text))
                    counts[row,side*self.bins+bucket,self.lookup.get(char,0)]+=1
        totals=counts.sum(axis=2,keepdims=True)
        return counts/np.maximum(totals,1)

    def forward(self,x):
        flat=(x@self.params['embedding']).reshape(len(x),-1)
        h=np.tanh(flat@self.params['w']+self.params['b'])
        logits=h@self.params['out']+self.params['bias'];logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
        return flat,h,p

    def gradients(self,x,y):
        flat,h,p=self.forward(x)
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean())
        delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
        dh=(delta@self.params['out'].T)*(1-h*h)
        df=(dh@self.params['w'].T).reshape(len(x),2*self.bins,-1)
        return loss,{'out':h.T@delta,'bias':delta.sum(axis=0),'w':flat.T@dh,'b':dh.sum(axis=0),
                     'embedding':np.einsum('nbv,nbe->ve',x,df)}

    def train(self,x,y,steps=1500,batch=64,rate=0.1):
        for _ in range(steps):
            ids=self.rng.integers(0,len(y),batch)
            _,grad=self.gradients(x[ids],y[ids])
            for key in self.params: self.params[key]-=rate*grad[key]
            self.updates+=1

    def measure(self,x,y):
        _,_,p=self.forward(x);pred=p.argmax(axis=1)
        confusion=np.zeros((2,2),dtype=int)
        np.add.at(confusion,(y,pred),1)
        # Generator emits [sender correct, sender swapped, recipient correct,
        # recipient swapped] for each record.
        if len(y)%4: raise ValueError('complete 4-example record groups required')
        both=(pred==y).reshape(-1,2).all(axis=1)
        return {'loss':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),
                'accuracy':float((pred==y).mean()),'confusion':confusion.tolist(),
                'both_claims_correct_in_role_swap_pairs':float(both.mean()),'predictions':pred.tolist()}

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        metadata={'type':'role_text_bins_v1','vocabulary':self.vocabulary,'bins':self.bins,
                  'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(metadata,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['type']!='role_text_bins_v1': raise ValueError('unknown type')
            model=cls(m['vocabulary'],m['bins'],d['embedding'].shape[1],d['b'].shape[0])
            model.params={k:d[k].copy() for k in model.params}
            model.updates=m['updates'];model.rng.bit_generator.state=m['rng_state']
        return model
