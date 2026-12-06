"""Tiny authored-development slot learner, not a general context interpreter.

Learns which situation slot an utterance points to. Entity names never enter
model features: the selected slot is resolved against supplied, sourced input.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .language_situation_evidence import reconcile_situation

SLOTS=('speaker','listener')
STATES=('affirmed','denied','conditional')


def features(utterance, size=512):
    if not isinstance(utterance,str) or not utterance or len(utterance.encode('utf-8'))>256:
        raise ValueError('bounded utterance required')
    vector=np.zeros(size,dtype=np.float64)
    # The n-gram representation is fixed and shallow; it does not parse meaning.
    text='^'+utterance+'$'
    for i in range(len(text)-1):
        digest=hashlib.sha256(text[i:i+2].encode('utf-8')).digest()
        vector[int.from_bytes(digest[:4],'big')%size]+=1.
    return vector/max(1.,vector.sum())


class SituationSlotStudent:
    def __init__(self, size=512):
        if type(size) is not int or not 16<=size<=4096:
            raise ValueError('bounded integer feature size required')
        self.size=size
        self.role_w=np.zeros((size,2),dtype=np.float64)
        self.state_w=np.zeros((size,3),dtype=np.float64)
        self.role_b=np.zeros(2,dtype=np.float64)
        self.state_b=np.zeros(3,dtype=np.float64)
        self.updates=0
        self.supported_mentions=set()
        self.supported_endings=set()

    def fit(self, rows, updates=400, rate=3.):
        if not isinstance(rows,list) or not rows or not 0<updates<=500 or not 0<rate<=5:
            raise ValueError('bounded author training required')
        if any(not isinstance(row['utterance'],str) or len(row['utterance'].split(' ',2))!=3
               for row in rows):
            raise ValueError('prototype training requires overt mention and ending')
        x=np.stack([features(row['utterance'],self.size) for row in rows])
        roles=np.array([SLOTS.index(row['slot']) for row in rows])
        states=np.array([STATES.index(row['state']) for row in rows])
        self.supported_mentions.update(row['utterance'].split(' ',2)[0] for row in rows)
        self.supported_endings.update(row['utterance'].split(' ',2)[2] for row in rows)
        def step(weights,bias,target):
            logits=x@weights+bias
            exp=np.exp(logits-logits.max(axis=1,keepdims=True))
            probs=exp/exp.sum(axis=1,keepdims=True)
            probs[np.arange(len(rows)),target]-=1.
            weights-=rate*(x.T@probs)/len(rows)
            bias-=rate*probs.mean(axis=0)
        for _ in range(updates):
            step(self.role_w,self.role_b,roles)
            step(self.state_w,self.state_b,states)
        if not all(np.isfinite(v).all() for v in
                   (self.role_w,self.state_w,self.role_b,self.state_b)):
            raise FloatingPointError('nonfinite student parameters')
        self.updates+=updates

    def predict(self, utterance, claims):
        situation=reconcile_situation(claims)
        x=features(utterance,self.size)
        attribution=situation['utterance_attribution']
        if attribution['status']!='asserted_not_world_verified' or attribution['value']!='direct':
            return {'status':'held','referent':None,'slot':None,'state':None,
                    'actual_help_occurred':None,
                    'reason':'unverified_or_quoted_utterance_attribution'}
        words=utterance.split(' ',2)
        if (self.updates==0 or len(words)!=3 or
                words[0] not in self.supported_mentions or
                words[2] not in self.supported_endings):
            return {'status':'held','referent':None,'slot':None,'state':None,
                    'actual_help_occurred':None,
                    'reason':'untrained_or_unsupported_expression'}
        slot=SLOTS[int(np.argmax(x@self.role_w+self.role_b))]
        state=STATES[int(np.argmax(x@self.state_w+self.state_b))]
        binding=situation[slot]
        if binding['status']!='asserted_not_world_verified':
            return {'status':'held','referent':None,'slot':None,'state':None,
                    'actual_help_occurred':None,
                    'reason':'untrained_or_missing_or_conflicting_situation'}
        return {'status':'answered','referent':binding['value'],'slot':slot,
                'state':state,'actual_help_occurred':None,
                'basis':{'utterance':utterance,'situation_sources':binding['sources']},
                'limitation':'author_development_not_world_verified'}

    def save_development(self, path):
        """Write an inference-only pilot checkpoint, never overwrite evidence."""
        if self.updates<=0:raise ValueError('untrained student')
        meta={'format':'situation_slot_student_dev_v1','size':self.size,
              'updates':self.updates,'mentions':sorted(self.supported_mentions),
              'endings':sorted(self.supported_endings),'operational_install':False}
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            np.savez(f,metadata=np.array(json.dumps(meta,ensure_ascii=False)),
                     role_w=self.role_w,state_w=self.state_w,
                     role_b=self.role_b,state_b=self.state_b)

    @classmethod
    def load_development(cls,path):
        with np.load(path,allow_pickle=False) as archive:
            if set(archive.files)!={'metadata','role_w','state_w','role_b','state_b'}:
                raise ValueError('snapshot inventory mismatch')
            meta=json.loads(str(archive['metadata']))
            if (set(meta)!={'format','size','updates','mentions','endings','operational_install'} or
                    meta['format']!='situation_slot_student_dev_v1' or
                    meta['operational_install'] is not False or
                    type(meta['updates']) is not int or meta['updates']<=0 or
                    not isinstance(meta['mentions'],list) or not meta['mentions'] or
                    not isinstance(meta['endings'],list) or not meta['endings']):
                raise ValueError('invalid development snapshot metadata')
            obj=cls(meta['size'])
            for name,shape in [('role_w',(obj.size,2)),('state_w',(obj.size,3)),
                               ('role_b',(2,)),('state_b',(3,))]:
                value=archive[name]
                if value.shape!=shape or value.dtype!=np.float64 or not np.isfinite(value).all():
                    raise ValueError('invalid parameter: '+name)
                setattr(obj,name,value.copy())
            if any(not isinstance(v,str) or not v for v in meta['mentions']+meta['endings']):
                raise ValueError('invalid training support')
            obj.supported_mentions=set(meta['mentions'])
            obj.supported_endings=set(meta['endings'])
            obj.updates=meta['updates']
            return obj
