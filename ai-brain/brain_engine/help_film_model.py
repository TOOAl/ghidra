"""FiLM-conditioned span head: question scales boundary states multiplicatively.

Fixes additive-only conditioning where question effect cancels across spans.
Not an operating brain; numerical prototype with explicit gradients.
"""
import numpy as np
from .h1a_span import utf8_view
from .single_help_model import SingleHelpModel


class HelpFilmModel(SingleHelpModel):
    """SingleHelpModel with FiLM span head replacing concatenated head.

    Original: h = tanh([boundary,q] @ W + b)
    FiLM:     q_proj = q @ W_film + b_film
              modulated = boundary * (1 + 0.5*tanh(q_proj))
              h = tanh(modulated @ W_head + b_head)
    """

    def __init__(self,*,helper_question='이 글에서 돕는 쪽으로 언급된 사람은 누구인가요?',
                 recipient_question='이 글에서 도움의 대상으로 언급된 사람은 누구인가요?',**kwargs):
        super().__init__(helper_question=helper_question,recipient_question=recipient_question,**kwargs)
        self.initial_seed=kwargs.get('seed',0)
        rng=np.random.default_rng(kwargs.get('seed',0)+999)
        # Replace 4h x head head_w with FiLM params; keep head_out/null/state unchanged.
        # Remove old head_w to avoid dead parameters.
        del self.params['head_w']
        self.params['film_w']=rng.normal(0.,.1,(2*self.hidden,2*self.hidden))
        self.params['film_bias']=np.zeros(2*self.hidden)
        self.params['head_w_film']=rng.normal(0.,.1,(2*self.hidden,self.head))
        # head_bias already exists from H1aSpan init (zeros head)

    def forward(self,text,question):
        ids,boundaries=utf8_view(text,self.max_text_bytes)
        qids,_=utf8_view(question,self.max_question_bytes)
        if not len(qids):raise ValueError('question must not be empty')
        f,rev,text_cache=self._encode(ids)
        qf,qr,question_cache=self._encode(qids)
        q=np.concatenate((qf[-1],qr[-1]))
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
                   modulated=modulated,h=h,q=q,pairs=pairs,q_proj=q_proj,scale=scale)
        return logp,cache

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
        grads['null_w']=delta[-1]*cache['q']
        grads['null_bias'][0]=delta[-1]
        length=len(cache['ids'])
        df,dr=np.zeros((length,self.hidden)),np.zeros((length,self.hidden))
        for i,boundary in enumerate(cache['boundaries']):
            if boundary>0:df[boundary-1]+=dboundary[i,:self.hidden]
            if boundary<length:dr[length-1-boundary]+=dboundary[i,self.hidden:]
        self._gru_backward(cache['text_cache'][0],df,'f',grads)
        self._gru_backward(cache['text_cache'][1],dr,'b',grads)
        qlength=len(cache['qids'])
        dqf,dqr=np.zeros((qlength,self.hidden)),np.zeros((qlength,self.hidden))
        dqf[-1],dqr[-1]=dq[:self.hidden],dq[self.hidden:]
        self._gru_backward(cache['question_cache'][0],dqf,'f',grads)
        self._gru_backward(cache['question_cache'][1],dqr,'b',grads)
        if not all(np.isfinite(v).all() for v in grads.values()):raise FloatingPointError('nonfinite gradients')
        return float(-logp[selected]),grads

    def joint_loss_grad(self,text,helper_span,recipient_span,state,*,state_weight=1.0):
        if helper_span is None or recipient_span is None:raise ValueError('both role targets required')
        if not isinstance(state_weight,(int,float)) or not np.isfinite(state_weight) or state_weight<0:
            raise ValueError('state_weight must be finite nonnegative')
        state_loss,state_grad=self.state_loss_grad(text,state)
        helper_loss,helper_grad=self.loss_grad(text,self.helper_question,helper_span)
        recipient_loss,recipient_grad=self.loss_grad(text,self.recipient_question,recipient_span)
        grads={k:.5*(helper_grad[k]+recipient_grad[k])+state_weight*state_grad[k] for k in self.params}
        return .5*(helper_loss+recipient_loss)+state_weight*state_loss,grads

    def role_loss_grad(self,text,role,target):
        if role not in ('helper','recipient'):raise ValueError('invalid role')
        if target is None:raise ValueError('role supervision required')
        q=self.helper_question if role=='helper' else self.recipient_question
        return self.loss_grad(text,q,target)

    def predict_components(self,text):
        state_logp,_=self.state_forward(text)
        return {'helper':self.predict(text,self.helper_question),
                'recipient':self.predict(text,self.recipient_question),
                'clause_state':self.STATES[int(state_logp.argmax())],
                'state_log_probabilities':dict(zip(self.STATES,map(float,state_logp))),
                'calibrated_abstention':False,'semantic_validated':False,
                'architecture':'film'}

    def snapshot_config(self):
        return {'architecture':'film','seed':self.initial_seed,'embedding':self.embedding,
                'hidden':self.hidden,'head':self.head,'max_text_bytes':self.max_text_bytes,
                'max_question_bytes':self.max_question_bytes,'helper_question':self.helper_question,
                'recipient_question':self.recipient_question}
