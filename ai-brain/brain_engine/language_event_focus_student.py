"""Authored-development token student for one explicitly supplied help event."""
import numpy as np
from .language_situation_student import features,STATES
from .language_situation_evidence import reconcile_situation

CLASSES=('speaker','listener','third_party','none')


def token_vector(words,i,size):
    return (features(words[i],size)+features('NEXT:'+ (words[i+1] if i+1<len(words) else '<END>'),size))/2


class EventFocusStudent:
    def __init__(self,source):
        if source.updates<=0:raise ValueError('trained state source required')
        self.source=source
        self.weights=np.zeros((source.size,4),dtype=np.float64)
        self.bias=np.zeros(4,dtype=np.float64)
        self.updates=0

    def token_features(self,words,i):
        return token_vector(words,i,self.source.size)

    def fit(self,rows,updates=400,rate=3.):
        if len(rows)!=18 or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded balanced training required')
        x=[];y=[]
        for row in rows:
            words=row['text'].split()
            if not 3<=len(words)<=12 or row['slot'] not in CLASSES[:3] or row['evidence']!=words[0]:
                raise ValueError('explicit first-token training label required')
            for i in range(len(words)):
                x.append(self.token_features(words,i))
                y.append(CLASSES.index(row['slot']) if i==0 else 3)
        x=np.stack(x);y=np.array(y)
        for _ in range(updates):
            logits=x@self.weights+self.bias
            scores=np.exp(logits-logits.max(axis=1,keepdims=True))
            probs=scores/scores.sum(axis=1,keepdims=True)
            probs[np.arange(len(y)),y]-=1
            self.weights-=rate*x.T@probs/len(y)
            self.bias-=rate*probs.mean(axis=0)
        self.updates=updates

    def predict_event(self,case):
        def held(reason):return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':reason}
        if self.updates<=0 or not isinstance(case,dict) or not isinstance(case.get('events'),list):
            return held('untrained_or_missing_event_contract')
        matches=[e for e in case['events'] if isinstance(e,dict) and e.get('event_id')==case.get('target_event_id')]
        if len(matches)!=1:return held('missing_or_duplicate_event')
        event=matches[0]
        text=case.get('utterance');span=event.get('span')
        if (not isinstance(text,str) or not isinstance(span,str) or not span or text.count(span)!=1 or
                event.get('attribution')!='direct' or not span.endswith(('도왔다.','돕지 않았다.')) or
                span.count('.')!=1):
            return held('unverified_or_unsupported_event_scope')
        situation=reconcile_situation(case.get('claims'))
        if any(situation[k]['status']!='asserted_not_world_verified' for k in ('speaker','listener','utterance_attribution')) or situation['utterance_attribution']['value']!='direct':
            return held('missing_or_conflicting_situation')
        words=span.split()
        candidates=[]
        for i in range(len(words)):
            x=self.token_features(words,i)
            logits=x@self.weights+self.bias
            probs=np.exp(logits-logits.max());probs/=probs.sum()
            label=int(probs.argmax())
            if label!=3 and probs[label]>=.5:candidates.append((i,label))
        if len(candidates)!=1:return held('ambiguous_evidence')
        index,label=candidates[0]
        slot=CLASSES[label]
        if slot in ('speaker','listener'):
            if words[index]!={'speaker':'내가','listener':'네가'}[slot]:return held('unsupported_deictic_form')
            referent=situation[slot]['value']
        else:
            word=words[index]
            if not word.endswith(('가','이')) or len(word)<2 or word in ('내가','네가'):
                return held('unsupported_third_party_form')
            referent=word[:-1]
        state=STATES[int(np.argmax(features(span,self.source.size)@self.source.state_w+self.source.state_b))]
        return {'status':'answered','referent':referent,'state':state,'actual_help_occurred':None,
                'slot':slot,'token_index':index,'reason':None,
                'limitation':'authored_development_supplied_event_scope_not_world_verified'}
