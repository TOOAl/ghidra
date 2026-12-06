"""Development-only learned token-level help/speech trigger detector."""
import numpy as np
from .language_situation_student import features

LABELS=('other','help','speech')


def token_vector(words,index,size=512):
    return (features(words[index],size)+
            features('NEXT:'+(words[index+1] if index+1<len(words) else '<END>'),size))/2


class EventTriggerStudent:
    def __init__(self,size=512):
        self.size=size
        self.weights=np.zeros((size,len(LABELS)),dtype=np.float64)
        self.bias=np.zeros(len(LABELS),dtype=np.float64)
        self.updates=0

    def fit(self,rows,updates=400,rate=3.):
        if not isinstance(rows,list) or len(rows)!=18 or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded authored trigger training required')
        xs=[];ys=[]
        for row in rows:
            words=row['text'].split()
            labels=row['labels']
            if not 2<=len(words)<=16 or not isinstance(labels,list) or len(labels)!=len(words) or any(label not in LABELS for label in labels):
                raise ValueError('token labels required')
            xs.extend(token_vector(words,i,self.size) for i in range(len(words)))
            ys.extend(LABELS.index(label) for label in labels)
        x=np.stack(xs);y=np.array(ys)
        for _ in range(updates):
            logits=x@self.weights+self.bias
            scores=np.exp(logits-logits.max(axis=1,keepdims=True))
            probs=scores/scores.sum(axis=1,keepdims=True)
            probs[np.arange(len(y)),y]-=1
            self.weights-=rate*x.T@probs/len(y)
            self.bias-=rate*probs.mean(axis=0)
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise FloatingPointError('nonfinite trigger student')
        self.updates=updates

    def predict(self,text):
        if self.updates<=0 or not isinstance(text,str) or len(text.encode('utf-8'))>256:
            return {'status':'held','help_indices':[],'speech_indices':[],'reason':'untrained_or_oversized'}
        words=text.split()
        if not words or len(words)>24:
            return {'status':'held','help_indices':[],'speech_indices':[],'reason':'invalid_token_count'}
        predicted={'help':[],'speech':[]}
        for i in range(len(words)):
            logits=token_vector(words,i,self.size)@self.weights+self.bias
            scores=np.exp(logits-logits.max());scores/=scores.sum()
            label=int(scores.argmax())
            if label!=0 and scores[label]>=.5:predicted[LABELS[label]].append(i)
        return {'status':'predicted','help_indices':predicted['help'],
                'speech_indices':predicted['speech'],'reason':None,
                'actual_help_occurred':None,'limitation':'authored_development_not_event_graph'}
