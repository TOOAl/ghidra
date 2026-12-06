"""Mean-pooled question + FiLM span head.

Fixes two bottlenecks:
- Question final-state pooling washes out middle differences (q diff ~0.0007).
- Additive conditioning cancels across spans.
Mean pooling preserves differing tokens; FiLM gives multiplicative interaction.
"""
import numpy as np
from .h1a_span import utf8_view
from .help_film_model import HelpFilmModel


class HelpMeanQFilmModel(HelpFilmModel):
    """FiLM model with mean-pooled question representation."""

    def _question_vector(self,qids):
        qf,qr,_=self._encode(qids)
        # Mean over all positions preserves middle tokens; concat mean_f + mean_r (2h)
        return np.concatenate((qf.mean(axis=0),qr.mean(axis=0)))

    def forward(self,text,question):
        ids,boundaries=utf8_view(text,self.max_text_bytes)
        qids,_=utf8_view(question,self.max_question_bytes)
        if not len(qids):raise ValueError('question must not be empty')
        f,rev,text_cache=self._encode(ids)
        qf,qr,question_cache=self._encode(qids)
        q=np.concatenate((qf.mean(axis=0),qr.mean(axis=0)))
        role_context_index=self._role_context_index(question)
        if role_context_index is not None:
            q=q+self.params['role_context'][role_context_index]
        prefixes=np.vstack((np.zeros((1,self.hidden)),f))
        suffixes=np.vstack((rev[::-1],np.zeros((1,self.hidden))))
        boundary_states=np.concatenate((prefixes,suffixes),axis=1)[boundaries]
        q_proj=q@self.params['film_w']+self.params['film_bias']
        scale=np.tanh(q_proj)
        modulated=boundary_states*(1+0.5*scale)
        h=np.tanh(modulated@self.params['head_w_film']+self.params['head_bias'])
        logits=h@self.params['head_out']+self.params['head_out_bias']
        pairs=[(i,j) for i in range(len(boundaries)) for j in range(i+1,len(boundaries))]
        scores=np.array([logits[i,0]+logits[j,1] for i,j in pairs]
                        +[float(q@self.params['null_w']+self.params['null_bias'][0])])
        if not np.isfinite(scores).all():raise FloatingPointError('nonfinite span scores')
        shifted=scores-scores.max()
        logp=shifted-np.log(np.exp(shifted).sum())
        cache=dict(ids=ids,qids=qids,boundaries=boundaries,text_cache=text_cache,
                   question_cache=question_cache,boundary_states=boundary_states,
                   modulated=modulated,h=h,q=q,pairs=pairs,q_proj=q_proj,scale=scale,
                   role_context_index=role_context_index)
        return logp,cache

    def _role_context_index(self,question):
        """Optional exact-prompt routing hook; base v4 has no task-token parameters."""
        return None

    def loss_grad(self,text,question,target):
        logp,cache=self.forward(text,question)
        if target is None:
            selected=len(cache['pairs'])
        else:
            if (not isinstance(target,(tuple,list)) or len(target)!=2
                    or any(type(i) is not int for i in target) or tuple(target) not in cache['pairs']):
                raise ValueError('target must be a nonempty Unicode character span or None')
            selected=cache['pairs'].index(tuple(target))
        delta=np.exp(logp);delta[selected]-=1
        grads={k:np.zeros_like(v) for k,v in self.params.items()}
        dlogits=np.zeros((len(cache['boundaries']),2))
        for weight,(i,j) in zip(delta[:-1],cache['pairs']):
            dlogits[i,0]+=weight;dlogits[j,1]+=weight
        grads['head_out']=cache['h'].T@dlogits
        grads['head_out_bias']=dlogits.sum(axis=0)
        dh=(dlogits@self.params['head_out'].T)*(1-cache['h']**2)
        grads['head_w_film']=cache['modulated'].T@dh
        grads['head_bias']=dh.sum(axis=0)
        dmodulated=dh@self.params['head_w_film'].T
        dboundary=dmodulated*(1+0.5*cache['scale'])
        dscale=(dmodulated*cache['boundary_states']).sum(axis=0)*0.5
        dq_proj=dscale*(1-cache['scale']**2)
        grads['film_w']=np.outer(cache['q'],dq_proj)
        grads['film_bias']=dq_proj
        dq=dq_proj@self.params['film_w'].T+delta[-1]*self.params['null_w']
        if cache['role_context_index'] is not None:
            grads['role_context'][cache['role_context_index']]+=dq
        grads['null_w']=delta[-1]*cache['q']
        grads['null_bias'][0]=delta[-1]
        length=len(cache['ids'])
        df,dr=np.zeros((length,self.hidden)),np.zeros((length,self.hidden))
        for i,boundary in enumerate(cache['boundaries']):
            if boundary>0:df[boundary-1]+=dboundary[i,:self.hidden]
            if boundary<length:dr[length-1-boundary]+=dboundary[i,self.hidden:]
        self._gru_backward(cache['text_cache'][0],df,'f',grads)
        self._gru_backward(cache['text_cache'][1],dr,'b',grads)
        # Mean pooling: gradient flows equally to all question positions
        qlength=len(cache['qids'])
        dqf=np.tile(dq[:self.hidden]/qlength,(qlength,1))
        dqr=np.tile(dq[self.hidden:]/qlength,(qlength,1))
        self._gru_backward(cache['question_cache'][0],dqf,'f',grads)
        self._gru_backward(cache['question_cache'][1],dqr,'b',grads)
        if not all(np.isfinite(v).all() for v in grads.values()):raise FloatingPointError('nonfinite gradients')
        return float(-logp[selected]),grads

    def snapshot_config(self):
        cfg=super().snapshot_config()
        cfg['architecture']='meanq_film'
        return cfg
