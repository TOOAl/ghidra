"""Oracle-structured positive Horn probe with explicit negative facts.

No text extraction, weights, world verification, contraposition or explosion.
Rules accept one positive premise only; this is a restricted diagnostic.
"""
from copy import deepcopy


def _atom(value):
    if not isinstance(value,tuple) or not value or any(not isinstance(s,str) or not s.strip() for s in value):
        raise ValueError('atom must be a nonempty tuple of nonblank strings')
    return value


class EvidenceRelationProbe:
    def __init__(self):
        self._records={}
        self._events=[]

    def add_fact(self,evidence_id,atom,positive=True):
        _atom(atom)
        if type(positive) is not bool:raise ValueError('positive must be bool')
        self._add(evidence_id,{'kind':'fact','atom':atom,'positive':positive})

    def add_rule(self,evidence_id,premise,conclusion):
        _atom(premise);_atom(conclusion)
        self._add(evidence_id,{'kind':'rule','premise':premise,'conclusion':conclusion})

    def _add(self,key,record):
        if not isinstance(key,str) or not key.strip() or key in self._records:
            raise ValueError('unique nonblank evidence id required; retracted ids cannot be reused')
        self._records[key]={**record,'active':True}
        self._events.append({'revision':len(self._events)+1,'operation':'add','evidence_id':key,'record':deepcopy(record)})

    def retract(self,key):
        if key not in self._records or not self._records[key]['active']:raise ValueError('active evidence id required')
        self._records[key]['active']=False
        self._events.append({'revision':len(self._events)+1,'operation':'retract','evidence_id':key})

    def query(self,atom):
        _atom(atom)
        positive={};negative={};rules=[]
        for key,record in self._records.items():
            if not record['active']:continue
            if record['kind']=='rule':rules.append((key,record))
            else:
                target=positive if record['positive'] else negative
                target.setdefault(record['atom'],[key])
        # Store one witness per derived atom, not every possible proof.
        changed=True
        while changed:
            changed=False
            for key,rule in rules:
                if rule['premise'] in positive and rule['conclusion'] not in positive:
                    positive[rule['conclusion']]=sorted(set(positive[rule['premise']]+[key]))
                    changed=True
        pos=atom in positive;neg=atom in negative
        status='both' if pos and neg else 'supported' if pos else 'refuted' if neg else 'unknown'
        return {'mode':'oracle_structured_diagnostic','revision':len(self._events),'query':atom,
                'status':status,'positive_witness':deepcopy(positive.get(atom,[])),
                'negative_witness':deepcopy(negative.get(atom,[])),
                'proof_coverage':'one_witness_per_polarity_not_all_proofs',
                'world_truth_verified':False,'learned_understanding_demonstrated':False,
                'assumptions':['Caller supplied correct atom identity, polarity and rule scope.',
                    'Positive rules are treated as material sufficient conditions within this restricted probe.',
                    'Negative facts do not trigger contraposition or negate other atoms.',
                    'Conflicting evidence is retained; no arbitrary conclusions from contradiction.']}

    def history(self):return deepcopy(self._events)
