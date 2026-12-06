"""Finite deterministic research sandbox, NOT a learned world/causal model.

Forward rule is supplied by humans. Backward filtering is conditional constraint
satisfaction, not discovery of real causes. Hypothesis counts are not probabilities.
Observations may be wrong; conflicts never silently overwrite earlier evidence.
"""
from copy import deepcopy
from itertools import product

VARIABLES = ('a_available', 'b_available', 'room_available')
OUTCOME = 'meeting_occurs'


def forward(conditions):
    """Toy closed-world rule; real meetings need many more conditions."""
    if set(conditions) != set(VARIABLES) or any(type(v) is not bool for v in conditions.values()):
        raise ValueError('three explicit Boolean conditions required')
    return all(conditions.values())


class BidirectionalProbe:
    def __init__(self):
        self._observations = {}

    def observe(self, evidence_id, field, value):
        if not isinstance(evidence_id,str) or not evidence_id or evidence_id in self._observations:
            raise ValueError('unique nonempty evidence ID required')
        if field not in (*VARIABLES, OUTCOME) or type(value) is not bool:
            raise ValueError('supported Boolean observation required; unknown is not false')
        self._observations[evidence_id] = {'field':field,'value':value,'active':True}
        return self.snapshot()

    def retract(self, evidence_id):
        self._observations[evidence_id]['active'] = False
        return self.snapshot()

    def snapshot(self):
        active = [item for item in self._observations.values() if item['active']]
        hypotheses = []
        for values in product((False,True),repeat=len(VARIABLES)):
            state = dict(zip(VARIABLES,values))
            predicted = forward(state)
            if all((predicted if item['field']==OUTCOME else state[item['field']]) == item['value'] for item in active):
                hypotheses.append({'conditions':state,'predicted_outcome':predicted})
        conflicts = [field for field in (*VARIABLES,OUTCOME)
                     if len({item['value'] for item in active if item['field']==field})>1]
        known_fields = {item['field'] for item in active}
        candidates = []
        if hypotheses:
            for field in VARIABLES:
                if field in known_fields:
                    continue
                no = sum(not h['conditions'][field] for h in hypotheses)
                yes = len(hypotheses)-no
                if no and yes:
                    candidates.append({'field':field,'false_branch_count':no,'true_branch_count':yes,
                                       'worst_case_remaining':max(no,yes)})
        # Deterministic minimax split over enumerated candidates, not information gain
        # under a justified probabilistic distribution, and not a learned policy.
        question = min(candidates,key=lambda item:item['worst_case_remaining']) if candidates else None
        forced = {field:hypotheses[0]['conditions'][field] for field in VARIABLES
                  if hypotheses and len({h['conditions'][field] for h in hypotheses})==1}
        return deepcopy({'status':'inconsistent_under_supplied_model' if not hypotheses else 'compatible_candidates',
                         'hypotheses':hypotheses,'candidate_count':len(hypotheses),
                         'forced_conditions_under_model':forced,
                         'possible_outcomes_under_model':sorted({h['predicted_outcome'] for h in hypotheses}),
                         'conflicting_observation_fields':conflicts,
                         'next_condition_to_check':question,'observations':self._observations,
                         'real_cause_established':False,'model_learned':False,
                         'limits':['closed_world_human_rule','no_real_world_causal_identification',
                                   'shared_rule_can_make_both_directions_wrong',
                                   'counts_are_not_probabilities','no_external_action_or_learning']})
