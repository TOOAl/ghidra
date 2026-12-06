"""Pair-supervised training objective for the generic character interaction model.

Pair identities/labels are authored supervision, not inferred semantics. They
never enter inference features. Backpropagates a general logit derivative.
"""
import numpy as np


def validate_pairs(rows):
    if not rows or len(rows)%2: raise ValueError('nonempty complete pairs required')
    for a,b in zip(rows[::2],rows[1::2]):
        if a['premise']!=b['premise'] or {a['label'],b['label']}!={0,1}:
            raise ValueError('pairs require shared record and complementary labels')
        # Check annotation grouping; do not use role strings as input features.
        if a['claim'].partition(':')[0]!=b['claim'].partition(':')[0]:
            raise ValueError('pair must address the same authored role')


def sample_pairs(rng,count,batch):
    if count<=0 or count%2 or batch<=0 or batch%2:
        raise ValueError('even positive dataset and case batch required')
    groups=rng.integers(0,count//2,batch//2)
    return np.column_stack([2*groups,2*groups+1]).reshape(-1)


def loss_delta(logits,labels,rank_weight=0.):
    y=np.asarray(labels)
    if len(y)==0 or logits.shape!=(len(y),2) or not np.all(np.isin(y,[0,1])):
        raise ValueError('aligned nonempty binary cases required')
    if rank_weight<0: raise ValueError('rank weight must be nonnegative')
    shifted=logits-logits.max(axis=1,keepdims=True)
    logsum=np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    logp=shifted-logsum;p=np.exp(logp)
    ce=float(-logp[np.arange(len(y)),y].mean())
    delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y)
    rank=0.
    if rank_weight:
        if len(y)%2 or np.any(y[::2]+y[1::2]!=1):
            raise ValueError('ranking requires adjacent complementary labels')
        score=(logits[:,1]-logits[:,0]).reshape(-1,2)
        direction=2*y[::2]-1
        margin=(score[:,0]-score[:,1])*direction
        rank=float(np.logaddexp(0,-margin).mean())
        # d softplus(-margin)/d margin, without exp overflow.
        dm=-np.exp(-np.logaddexp(0,margin))/len(margin)
        ds=np.column_stack([dm*direction,-dm*direction]).reshape(-1)
        delta[:,1]+=rank_weight*ds;delta[:,0]-=rank_weight*ds
    return ce+rank_weight*rank,delta,{'ce':ce,'rank':rank}


def gradients(model,x,y,rank_weight=0.):
    z,flat=model.features(x)
    h=np.tanh(flat@model.params['w']+model.params['b'])
    logits=h@model.params['out']+model.params['bias']
    loss,delta,components=loss_delta(logits,y,rank_weight)
    dh=(delta@model.params['out'].T)*(1-h*h)
    df=dh@model.params['w'].T
    direct=z.shape[1]*z.shape[2];dz=df[:,:direct].reshape(z.shape).copy()
    if model.interaction:
        dc=df[:,direct:].reshape(len(x),model.bins,model.bins,z.shape[2])
        dz[:,:model.bins]+=(dc*z[:,None,model.bins:,:]).sum(axis=2)
        dz[:,model.bins:]+=(dc*z[:,:model.bins,None,:]).sum(axis=1)
    return loss,{'out':h.T@delta,'bias':delta.sum(axis=0),'w':flat.T@dh,'b':dh.sum(axis=0),
                 'embedding':np.einsum('nbv,nbe->ve',x,dz)},components
