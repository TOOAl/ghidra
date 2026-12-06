"""Shared raw-record/claim encoding and idempotent min/max record pooling.

Only explicit newline record boundaries are supplied. No event/role/value parser
is used. Pooling assumes duplicates and order have no epistemic weight here.
"""
import json
import numpy as np
from .multi_evidence_learner import MultiEvidenceLearner
from .role_text_learner import RoleTextLearner


class RecordSetLearner(MultiEvidenceLearner):
    def __init__(self,base):
        self.vocabulary=list(base.vocabulary);self.lookup=dict(base.lookup)
        self.bins=base.bins;self.interaction=True;self.updates=0
        self.rng=np.random.default_rng();self.rng.bit_generator.state=base.rng.bit_generator.state
        self.params={k:base.params[k].copy() for k in ['embedding','w','b','bias']}
        self.params['out']=np.concatenate([base.params['out']/2,base.params['out']/2],axis=0)

    def encode(self,pairs):
        records=[p.split('\n') if p else [] for p,q in pairs]
        count=max(1,max((len(r) for r in records),default=0))
        v=len(self.vocabulary);b=self.bins
        rx=np.zeros((len(pairs),count,b,v));qx=np.zeros((len(pairs),b,v));mask=np.zeros((len(pairs),count),dtype=bool)
        # Reuse only generic character-position binning, not semantic parsing.
        for i,((premise,claim),items) in enumerate(zip(pairs,records)):
            for j,text in enumerate(items):
                encoded=RoleTextLearner.encode(self,[(text,claim)])[0]
                rx[i,j]=encoded[:b];qx[i]=encoded[b:];mask[i,j]=True
            if not items: qx[i]=RoleTextLearner.encode(self,[('',claim)])[0,b:]
        return rx,qx,mask

    def cache(self,x):
        rx,qx,mask=x;n,r=mask.shape;b=self.bins
        rz=rx@self.params['embedding'];qz=qx@self.params['embedding']
        qb=np.broadcast_to(qz[:,None],(n,r,b,qz.shape[-1]))
        cross=rz[:,:,:,None,:]*qb[:,:,None,:,:]
        flat=np.concatenate([rz.reshape(n,r,-1),qb.reshape(n,r,-1),cross.reshape(n,r,-1)],axis=2)
        h=np.tanh(flat@self.params['w']+self.params['b'])
        valid=mask.any(axis=1)
        lo=np.where(mask[:,:,None],h,np.inf).min(axis=1)
        hi=np.where(mask[:,:,None],h,-np.inf).max(axis=1)
        lo[~valid]=0;hi[~valid]=0
        if getattr(self,'pooling','minmax')=='center_spread':
            pooled=np.concatenate([(lo+hi)/2,(hi-lo)/2],axis=1)
        else:
            pooled=np.concatenate([lo,hi],axis=1)
        logits=pooled@self.params['out']+self.params['bias'];logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits);p/=p.sum(axis=1,keepdims=True)
        return rx,qx,mask,rz,qz,qb,flat,h,lo,hi,pooled,p

    def forward(self,x):
        *_,h,lo,hi,pooled,p=self.cache(x)
        return pooled,h,p

    def loss_delta(self,pooled,p,y):
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean())
        delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
        return loss,delta

    def gradients(self,x,y):
        rx,qx,mask,rz,qz,qb,flat,h,lo,hi,pooled,p=self.cache(x)
        n,r=mask.shape;b=self.bins;e=rz.shape[-1];hidden=h.shape[-1]
        loss,delta=self.loss_delta(pooled,p,y)
        dp=delta@self.params['out'].T
        if getattr(self,'pooling','minmax')=='center_spread':
            center,spread=np.split(dp,2,axis=1)
            dp=np.concatenate([(center-spread)/2,(center+spread)/2],axis=1)
        low=(h==lo[:,None,:])&mask[:,:,None];high=(h==hi[:,None,:])&mask[:,:,None]
        dh=low/np.maximum(low.sum(axis=1,keepdims=True),1)*dp[:,None,:hidden]
        dh+=high/np.maximum(high.sum(axis=1,keepdims=True),1)*dp[:,None,hidden:]
        dh*=1-h*h
        df=dh@self.params['w'].T
        dr=df[:,:,:b*e].reshape(n,r,b,e).copy()
        dq=df[:,:,b*e:2*b*e].reshape(n,r,b,e).copy()
        dc=df[:,:,2*b*e:].reshape(n,r,b,b,e)
        dr+=(dc*qb[:,:,None,:,:]).sum(axis=3)
        dq+=(dc*rz[:,:,:,None,:]).sum(axis=2)
        de=np.einsum('nrbv,nrbe->ve',rx,dr)+np.einsum('nbv,nbe->ve',qx,dq.sum(axis=1))
        return loss,{'out':pooled.T@delta,'bias':delta.sum(axis=0),
          'w':np.einsum('nrf,nrh->fh',flat,dh),'b':dh.sum(axis=(0,1)),'embedding':de}

    def save(self,path):
        kind='record_set_center_spread_v1' if getattr(self,'pooling','minmax')=='center_spread' else 'record_set_minmax_v1'
        m={'type':kind,'vocabulary':self.vocabulary,'bins':self.bins,
           'updates':self.updates,'rng_state':self.rng.bit_generator.state}
        np.savez(path,metadata=json.dumps(m,ensure_ascii=False),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(str(d['metadata']))
            if m['type'] not in ('record_set_minmax_v1','record_set_center_spread_v1'): raise ValueError('unknown checkpoint')
            obj=cls.__new__(cls);obj.vocabulary=m['vocabulary'];obj.lookup={c:i for i,c in enumerate(obj.vocabulary)}
            obj.pooling='center_spread' if m['type']=='record_set_center_spread_v1' else 'minmax'
            obj.bins=m['bins'];obj.interaction=True;obj.updates=m['updates']
            obj.rng=np.random.default_rng();obj.rng.bit_generator.state=m['rng_state']
            obj.params={k:d[k].copy() for k in ['embedding','w','b','out','bias']}
        return obj
