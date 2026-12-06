"""Trainable character next-token pilot, not a reading-comprehension system.

A fixed context embedding MLP with manually implemented SGD. NumPy required.
Checkpoints do not use pickle and preserve RNG state for exact resumption.
"""
import json
from pathlib import Path
import numpy as np


class TinyTextModel:
    def __init__(self, vocabulary, context=24, embedding=8, hidden=48, seed=7):
        if len(set(vocabulary)) != len(vocabulary) or vocabulary[:2] != ['<UNK>', '<BOS>']:
            raise ValueError('vocabulary must have unique symbols and UNK/BOS prefix')
        self.vocabulary=list(vocabulary)
        self.lookup={char:i for i,char in enumerate(vocabulary)}
        self.context=context
        self.rng=np.random.default_rng(seed)
        self.updates=0
        self.params={
            'embedding':self.rng.normal(0,0.1,(len(vocabulary),embedding)),
            'hidden_w':self.rng.normal(0,(context*embedding)**-0.5,(context*embedding,hidden)),
            'hidden_b':np.zeros(hidden),
            'output_w':self.rng.normal(0,hidden**-0.5,(hidden,len(vocabulary))),
            'output_b':np.zeros(len(vocabulary))}

    def examples(self, sentences):
        xs=[]; ys=[]
        for sentence in sentences:
            tokens=[self.lookup.get(c,0) for c in sentence+'\n']
            history=[1]*self.context
            for token in tokens:
                xs.append(history[-self.context:]);ys.append(token);history.append(token)
        if not ys: raise ValueError('empty corpus')
        return np.array(xs,dtype=np.int64),np.array(ys,dtype=np.int64)

    def forward(self, x):
        flat=self.params['embedding'][x].reshape(len(x),-1)
        hidden=np.tanh(flat@self.params['hidden_w']+self.params['hidden_b'])
        logits=hidden@self.params['output_w']+self.params['output_b']
        logits-=logits.max(axis=1,keepdims=True)
        exp=np.exp(logits)
        probs=exp/exp.sum(axis=1,keepdims=True)
        return flat,hidden,probs

    def gradients(self,x,y):
        flat,hidden,probs=self.forward(x)
        loss=float(-np.log(np.maximum(probs[np.arange(len(y)),y],1e-300)).mean())
        delta=probs.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
        dh=(delta@self.params['output_w'].T)*(1-hidden**2)
        grads={'output_w':hidden.T@delta,'output_b':delta.sum(axis=0),
               'hidden_w':flat.T@dh,'hidden_b':dh.sum(axis=0)}
        de=(dh@self.params['hidden_w'].T).reshape(len(x),self.context,-1)
        grads['embedding']=np.zeros_like(self.params['embedding'])
        np.add.at(grads['embedding'],x,de)
        return loss,grads

    def train(self,x,y,steps=200,batch=64,rate=0.08):
        for _ in range(steps):
            ids=self.rng.integers(0,len(y),size=batch)
            _,grads=self.gradients(x[ids],y[ids])
            for key in self.params: self.params[key]-=rate*grads[key]
            self.updates+=1

    def evaluate(self,x,y):
        loss=0.0;correct=0
        for start in range(0,len(y),256):
            target=y[start:start+256]
            _,_,probs=self.forward(x[start:start+256])
            loss+=float(-np.log(np.maximum(probs[np.arange(len(target)),target],1e-300)).sum())
            correct+=int((probs.argmax(axis=1)==target).sum())
        return {'characters':len(y),'mean_cross_entropy':loss/len(y),
                'next_character_accuracy':correct/len(y),'unknown_fraction':float((y==0).mean())}

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        metadata={'vocabulary':self.vocabulary,'context':self.context,'updates':self.updates,
                  'rng_state':self.rng.bit_generator.state,'type':'tiny_character_mlp_v1'}
        np.savez(path,metadata=json.dumps(metadata,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            m=json.loads(str(data['metadata']))
            if m['type']!='tiny_character_mlp_v1': raise ValueError('unknown checkpoint type')
            model=cls(m['vocabulary'],m['context'],data['embedding'].shape[1],data['hidden_b'].shape[0])
            for key in model.params: model.params[key]=data[key].copy()
            model.updates=m['updates'];model.rng.bit_generator.state=m['rng_state']
        return model
