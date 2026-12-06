"""Development-only learned token selector; not a general semantic parser."""
import json
from pathlib import Path
import numpy as np
from .language_situation_student import SituationSlotStudent,features,SLOTS,STATES
from .language_situation_evidence import reconcile_situation

CLASSES=('speaker','listener','none')


class TokenEvidenceStudent:
    def __init__(self,source_student):
        if not isinstance(source_student,SituationSlotStudent) or source_student.updates<=0:
            raise ValueError('trained source student required')
        self.source=source_student
        self.weights=np.zeros((source_student.size,3),dtype=np.float64)
        self.bias=np.zeros(3,dtype=np.float64)
        self.updates=0

    def fit(self,rows,updates=400,rate=3.):
        if not isinstance(rows,list) or not rows or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded token training required')
        tokens=[];labels=[]
        for row in rows:
            words=row['utterance'].split()
            if len(words)<3 or row['slot'] not in SLOTS:
                raise ValueError('overt authored training rows required')
            tokens.extend(words)
            labels.extend([CLASSES.index(row['slot'])]+[2]*(len(words)-1))
        x=np.stack([features(word,self.source.size) for word in tokens])
        targets=np.array(labels)
        for _ in range(updates):
            logits=x@self.weights+self.bias
            scores=np.exp(logits-logits.max(axis=1,keepdims=True))
            probs=scores/scores.sum(axis=1,keepdims=True)
            probs[np.arange(len(targets)),targets]-=1.
            self.weights-=rate*x.T@probs/len(targets)
            self.bias-=rate*probs.mean(axis=0)
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise FloatingPointError('nonfinite pointer weights')
        self.updates+=updates

    def _token_vector(self,words,i):
        return features(words[i],self.source.size)

    def predict(self,utterance,claims):
        situation=reconcile_situation(claims)
        def held(reason):
            return {'status':'held','referent':None,'state':None,
                    'actual_help_occurred':None,'reason':reason}
        attribution=situation['utterance_attribution']
        if attribution['status']!='asserted_not_world_verified' or attribution['value']!='direct':
            return held('unverified_or_quoted_utterance')
        if self.updates<=0:return held('untrained_pointer')
        words=utterance.split() if isinstance(utterance,str) else []
        if not words or len(words)>24:return held('missing_or_oversized_utterance')
        candidates=[]
        for i,word in enumerate(words):
            vec=self._token_vector(words,i)
            logits=vec@self.weights+self.bias
            scores=np.exp(logits-logits.max())
            probs=scores/scores.sum()
            class_id=int(probs.argmax())
            if class_id!=2 and probs[class_id]>=.5:
                candidates.append((i,CLASSES[class_id]))
        if len(candidates)!=1:return held('missing_or_ambiguous_evidence_token')
        _,slot=candidates[0]
        binding=situation[slot]
        if binding['status']!='asserted_not_world_verified':
            return held('missing_or_conflicting_referent_source')
        # State is still the original whole-utterance student head, not a
        # learned proof about nested negation or real-world event occurrence.
        x=features(utterance,self.source.size)
        state=STATES[int(np.argmax(x@self.source.state_w+self.source.state_b))]
        return {'status':'answered','referent':binding['value'],'state':state,
                'actual_help_occurred':None,'token_index':candidates[0][0],
                'slot':slot,'basis':{'utterance':utterance,'situation_sources':binding['sources']},
                'limitation':'author_development_not_world_verified'}

    def save_development(self,path):
        if self.updates<=0:raise ValueError('untrained pointer')
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            np.savez(f,metadata=np.array(json.dumps({'format':'token_evidence_student_dev_v1',
                        'size':self.source.size,'updates':self.updates,
                        'operational_install':False})),
                     weights=self.weights,bias=self.bias)

    @classmethod
    def load_development(cls,path,source):
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!={'metadata','weights','bias'}:
                raise ValueError('pointer snapshot inventory mismatch')
            meta=json.loads(str(archive['metadata']))
            if (set(meta)!={'format','size','updates','operational_install'} or
                    meta['format']!='token_evidence_student_dev_v1' or
                    meta['operational_install'] is not False or
                    type(meta['updates']) is not int or meta['updates']<=0 or
                    meta['size']!=source.size):
                raise ValueError('invalid pointer metadata')
            obj=cls(source)
            for key,shape in [('weights',(source.size,3)),('bias',(3,))]:
                value=archive[key]
                if value.shape!=shape or value.dtype!=np.float64 or not np.isfinite(value).all():
                    raise ValueError('invalid pointer parameter')
                setattr(obj,key,value.copy())
            obj.updates=meta['updates']
            return obj
