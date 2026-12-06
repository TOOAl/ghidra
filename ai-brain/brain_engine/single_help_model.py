"""Untrained shared H1a roles + three-way text-state head, numerical prototype.

No semantic certification, abstention calibration or checkpoint compatibility.
"""
import numpy as np
from .h1a_span import H1aSpan, utf8_view


class SingleHelpModel(H1aSpan):
    STATES=('affirmed','denied','conditional')

    def __init__(self,*,helper_question='이 글에서 돕는 쪽으로 언급된 사람은 누구인가요?',
                 recipient_question='이 글에서 도움의 대상으로 언급된 사람은 누구인가요?',**kwargs):
        super().__init__(**kwargs)
        for question in [helper_question,recipient_question]:
            ids,_=utf8_view(question,self.max_question_bytes)
            if not len(ids):raise ValueError('nonempty role questions required')
        self.helper_question=helper_question;self.recipient_question=recipient_question
        # Separate initialization stream preserves the inherited seeded parameters.
        rng=np.random.default_rng(kwargs.get('seed',0))
        self.params['state_w']=rng.normal(0.,.1,(2*self.hidden,3))
        self.params['state_bias']=np.zeros(3)

    def state_forward(self,text):
        ids,_=utf8_view(text,self.max_text_bytes)
        if not len(ids):raise ValueError('nonempty single-clause text required')
        f,rev,cache=self._encode(ids)
        summary=np.concatenate((f[-1],rev[-1]))
        scores=summary@self.params['state_w']+self.params['state_bias']
        if not np.isfinite(scores).all():raise FloatingPointError('nonfinite state scores')
        shifted=scores-scores.max()
        logp=shifted-np.log(np.exp(shifted).sum())
        return logp,{'summary':summary,'encoder_cache':cache,'length':len(ids)}

    def state_loss_grad(self,text,state):
        if state not in self.STATES:raise ValueError('supervised state must be affirmed, denied or conditional')
        logp,cache=self.state_forward(text)
        selected=self.STATES.index(state);delta=np.exp(logp);delta[selected]-=1
        grads={k:np.zeros_like(v) for k,v in self.params.items()}
        grads['state_w']=np.outer(cache['summary'],delta)
        grads['state_bias']=delta
        dsummary=self.params['state_w']@delta
        df=np.zeros((cache['length'],self.hidden));dr=np.zeros_like(df)
        df[-1]=dsummary[:self.hidden];dr[-1]=dsummary[self.hidden:]
        self._gru_backward(cache['encoder_cache'][0],df,'f',grads)
        self._gru_backward(cache['encoder_cache'][1],dr,'b',grads)
        if not all(np.isfinite(v).all() for v in grads.values()):raise FloatingPointError('nonfinite gradients')
        return float(-logp[selected]),grads

    def joint_loss_grad(self,text,helper_span,recipient_span,state):
        # Full supervision only. None must not silently become a negative role label.
        if helper_span is None or recipient_span is None:raise ValueError('both role targets required')
        state_loss,state_grad=self.state_loss_grad(text,state)
        helper_loss,helper_grad=super().loss_grad(text,self.helper_question,helper_span)
        recipient_loss,recipient_grad=super().loss_grad(text,self.recipient_question,recipient_span)
        grads={k:.5*(helper_grad[k]+recipient_grad[k])+state_grad[k] for k in self.params}
        return .5*(helper_loss+recipient_loss)+state_loss,grads

    def predict_components(self,text):
        state_logp,_=self.state_forward(text)
        return {'helper':super().predict(text,self.helper_question),
                'recipient':super().predict(text,self.recipient_question),
                'clause_state':self.STATES[int(state_logp.argmax())],
                'state_log_probabilities':dict(zip(self.STATES,map(float,state_logp))),
                'calibrated_abstention':False,'semantic_validated':False,
                'warning':'Argmax state is not confidence or world truth; role outputs may be NULL.'}
