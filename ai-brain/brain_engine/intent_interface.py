"""Two-stage learned question interface; no semantic labels accepted at inference."""
import numpy as np


def logsoftmax(x):
    shifted=x-x.max(axis=1,keepdims=True)
    return shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))


class QuestionIntent:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.params={'w':rng.normal(0,.1,(128,64)),'b':np.zeros(64),
                     'out':rng.normal(0,.1,(64,4)),'bias':np.zeros(4)}

    def forward(self,q):
        h=np.tanh(q@self.params['w']+self.params['b'])
        return h,logsoftmax(h@self.params['out']+self.params['bias'])

    def loss_grad(self,q,y):
        h,lp=self.forward(q);d=np.exp(lp);d[np.arange(len(y)),y]-=1;d/=len(y)
        dh=(d@self.params['out'].T)*(1-h*h)
        return float(-lp[np.arange(len(y)),y].mean()),{'w':q.T@dh,'b':dh.sum(axis=0),'out':h.T@d,'bias':d.sum(axis=0)}

    def save(self,path):np.savez(path,**self.params)


class IntentInterface:
    def __init__(self,seed,arm,classifier):
        if arm not in ('frozen_question_vector','learned_intent_interface'):raise ValueError('unknown arm')
        self.arm=arm
        self.classifier=classifier
        rng=np.random.default_rng(seed)
        self.params={'sentence':rng.normal(0,.1,(128,64)),'b':np.zeros(64),
                     'out':rng.normal(0,.1,64),'adapter':rng.normal(0,.1,(4,64))}

    def forward(self,s,q):
        raw,lp=self.classifier.forward(q)
        probabilities=np.exp(lp)
        condition=raw if self.arm=='frozen_question_vector' else probabilities@self.params['adapter']
        h=np.tanh(s@self.params['sentence']+condition[:,None,:]+self.params['b'])
        return (h,probabilities),logsoftmax(h@self.params['out'])

    def loss_grad(self,s,q,y):
        (h,probabilities),lp=self.forward(s,q)
        d=np.exp(lp);d[np.arange(len(y)),y]-=1;d/=len(y)
        dh=d[:,:,None]*self.params['out']*(1-h*h)
        gradients={'sentence':s.reshape(-1,128).T@dh.reshape(-1,64),'b':dh.sum(axis=(0,1)),
                   'out':np.sum(h*d[:,:,None],axis=(0,1)),
                   'adapter': probabilities.T@dh.sum(axis=1) if self.arm=='learned_intent_interface' else np.zeros_like(self.params['adapter'])}
        return float(-lp[np.arange(len(y)),y].mean()),gradients

    def save(self,path):
        np.savez(path,**self.params,**{'frozen_'+k:v for k,v in self.classifier.params.items()})
