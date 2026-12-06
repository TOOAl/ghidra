"""Role-only and separate-head controls; not an operating brain or trained model."""
import numpy as np
from .h1a_span import H1aSpan
from .single_help_model import SingleHelpModel

ROLE_HEAD_KEYS=('head_w','head_bias','head_out','head_out_bias','null_w','null_bias')


class HelpComparisonModel(SingleHelpModel):
    def __init__(self,*,role_heads='shared',**kwargs):
        if role_heads not in ('shared','separate'):raise ValueError('invalid role-head routing')
        super().__init__(**kwargs)
        self.role_heads=role_heads
        self.initial_seed=kwargs.get('seed',0)
        if role_heads=='separate':
            for key in ROLE_HEAD_KEYS:self.params['recipient__'+key]=self.params[key].copy()

    def _role_view(self,role):
        if role not in ('helper','recipient'):raise ValueError('invalid role')
        # A fresh view, never swap or mutate self.params to switch branches.
        view=H1aSpan.__new__(H1aSpan)
        view.__dict__=self.__dict__.copy()
        view.params={k:v for k,v in self.params.items() if not k.startswith('recipient__') and not k.startswith('state_')}
        if role=='recipient' and self.role_heads=='separate':
            for key in ROLE_HEAD_KEYS:view.params[key]=self.params['recipient__'+key]
        return view

    def role_forward(self,text,role,*,question=None):
        if role not in ('helper','recipient'):raise ValueError('invalid role')
        q=(self.helper_question if role=='helper' else self.recipient_question) if question is None else question
        return self._role_view(role).forward(text,q)

    def role_loss_grad(self,text,role,target):
        if target is None:raise ValueError('role supervision required')
        view=self._role_view(role)
        question=self.helper_question if role=='helper' else self.recipient_question
        loss,local=view.loss_grad(text,question,target)
        grads={k:np.zeros_like(v) for k,v in self.params.items()}
        for key,value in local.items():
            dest='recipient__'+key if role=='recipient' and self.role_heads=='separate' and key in ROLE_HEAD_KEYS else key
            grads[dest]+=value
        return loss,grads

    def comparison_loss_grad(self,text,helper_span,recipient_span,state,*,include_state,state_weight=1.0):
        if type(include_state) is not bool:raise ValueError('include_state must be bool')
        if not isinstance(state_weight,(int,float)) or not np.isfinite(state_weight) or state_weight<0:
            raise ValueError('state_weight must be finite nonnegative')
        hl,hg=self.role_loss_grad(text,'helper',helper_span)
        rl,rg=self.role_loss_grad(text,'recipient',recipient_span)
        loss=.5*(hl+rl);grads={k:.5*(hg[k]+rg[k]) for k in self.params}
        if include_state:
            sl,sg=self.state_loss_grad(text,state);loss+=state_weight*sl
            for key in grads:grads[key]+=state_weight*sg[key]
        return loss,grads

    def joint_loss_grad(self,text,helper_span,recipient_span,state):
        return self.comparison_loss_grad(text,helper_span,recipient_span,state,include_state=True)

    def predict_components(self,text):
        logp,_=self.state_forward(text)
        return {'helper':self._role_view('helper').predict(text,self.helper_question),
                'recipient':self._role_view('recipient').predict(text,self.recipient_question),
                'clause_state':self.STATES[int(logp.argmax())],
                'state_log_probabilities':dict(zip(self.STATES,map(float,logp))),
                'calibrated_abstention':False,'semantic_validated':False,
                'role_heads':self.role_heads}

    def snapshot_config(self):
        return {'role_heads':self.role_heads,'seed':self.initial_seed,'embedding':self.embedding,
                'hidden':self.hidden,'head':self.head,'max_text_bytes':self.max_text_bytes,
                'max_question_bytes':self.max_question_bytes,'helper_question':self.helper_question,
                'recipient_question':self.recipient_question}


def make_comparison_condition(condition,*,seed=7,**dimensions):
    """Return (model, include_state_loss) without training or choosing data."""
    if condition not in ('C0','C1','C2','C3'):raise ValueError('unknown comparison condition')
    if any(k not in {'embedding','hidden','head','max_text_bytes','max_question_bytes'} for k in dimensions):
        raise ValueError('condition semantics cannot be overridden through dimensions')
    questions={'helper_question':'H','recipient_question':'R'} if condition=='C2' else {}
    model=HelpComparisonModel(role_heads='separate' if condition=='C3' else 'shared',
                              seed=seed,**questions,**dimensions)
    return model,condition=='C0'


def question_sensitivity(model,text,role):
    """Hold routed head fixed; change only question. No labels or updates."""
    a,ac=model.role_forward(text,role,question=model.helper_question)
    b,bc=model.role_forward(text,role,question=model.recipient_question)
    def probs(x):
        z=np.exp(x-x.max());return z/z.sum()
    return {'role_branch':role,'full_tv':float(.5*np.abs(np.exp(a)-np.exp(b)).sum()),
            'nonnull_tv':float(.5*np.abs(probs(a[:-1])-probs(b[:-1])).sum()) if ac['pairs'] else None,
            'argmax_equal':bool(a.argmax()==b.argmax()),
            'scope':'within fixed branch; cross-branch difference is not question sensitivity'}
