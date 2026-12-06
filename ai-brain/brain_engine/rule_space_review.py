"""Finite alternative-model audit; hand-chosen hypothesis families, not causal discovery.

Universal mode permits every deterministic Boolean truth table over 3 features.
It MUST abstain on every unseen state: a deliberate identifiability boundary.
"""
from itertools import product, combinations
from .learned_condition_probe import state_tuple

STATES=tuple(product((False,True),repeat=3))


def rule_tables(mode):
    if mode not in ('conjunction','expanded','universal'):
        raise ValueError('unknown hypothesis family')
    if mode=='universal':
        return tuple(product((False,True),repeat=8))
    tables=set()
    for size in range(4):
        for subset in combinations(range(3),size):
            tables.add(tuple(all(x[i] for i in subset) for x in STATES))
            if mode=='expanded' and subset:
                tables.add(tuple(any(x[i] for i in subset) for x in STATES))
    if mode=='expanded':
        for i in range(3):
            tables.add(tuple(not x[i] for x in STATES))
        for i,j in combinations(range(3),2):
            tables.add(tuple(x[i]!=x[j] for x in STATES))
    return tuple(sorted(tables))


class RuleSpaceReview:
    def __init__(self, mode='expanded'):
        self._tables=rule_tables(mode)
        self.mode=mode
        self._examples=[]

    def observe(self, values, outcome):
        values=state_tuple(values,3)
        if type(outcome) is not bool:
            raise ValueError('Boolean outcome required')
        self._examples.append((STATES.index(values),outcome))

    def candidates(self):
        return tuple(table for table in self._tables if all(table[index]==value for index,value in self._examples))

    def predict(self, values):
        values=state_tuple(values,3)
        candidates=self.candidates()
        outcomes=sorted({table[STATES.index(values)] for table in candidates})
        return {'prediction':outcomes[0] if len(outcomes)==1 else None,
                'possible_outcomes':outcomes,'candidate_count':len(candidates),
                'status':'inconsistent_with_observations' if not candidates else
                         'alternative_models_disagree' if len(outcomes)>1 else 'agreement_only_within_supplied_family',
                'real_cause_established':False,'family':self.mode}
