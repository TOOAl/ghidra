#!/usr/bin/env python3
"""Public synthetic inductive-learning experiment, not language-model training."""
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.learned_condition_probe import ConjunctionLearner, TinyLogisticLearner


def environment(state):
    # Only driver evaluates ground truth; learners never receive this function.
    return all(state)


def evaluate(learner, states):
    return [{'conditions':list(x),'actual':environment(x),'score_uncalibrated':learner.score(x),
             'prediction':learner.score(x)>=0.5} for x in states]


def main():
    initial=[(True,True,True),(False,True,True),(True,False,True)]
    # Public development split; no independent holdout claim or tuning on test labels.
    remaining=[x for x in product((False,True),repeat=3) if x not in initial]
    rule=ConjunctionLearner()
    examples=[(x,environment(x)) for x in initial]
    for x,y in examples:
        rule.observe(x,y)
    before_rules=[list(x) for x in rule.candidates()]
    query=rule.choose_query(remaining)
    before_neural=TinyLogisticLearner()
    before_fit=before_neural.fit(examples)
    query_before={'rule_prediction':rule.predict(query),'numeric_score_uncalibrated':before_neural.score(query),
                  'numeric_prediction':before_neural.score(query)>=0.5}
    outcome=environment(query)
    rule.observe(query,outcome)
    after=TinyLogisticLearner()
    after_fit=after.fit(examples+[(query,outcome)])
    test=[x for x in remaining if x!=query]
    report={'status':'public_synthetic_learning_experiment',
            'feature_names':['a_available','b_available','room_available'],
            'initial_examples':[{'conditions':list(x),'outcome':y} for x,y in examples],
            'before_rules':before_rules,'selected_query':list(query),'query_prediction_before':query_before,
            'query_observed_outcome':outcome,'after_rules':[list(x) for x in rule.candidates()],
            'numeric_before_fit':before_fit,'numeric_after_fit':after_fit,
            'query_numeric_score_after':after.score(query),
            'test_before':evaluate(before_neural,test),'test_after':evaluate(after,test),
            'constant_false_test_correct':sum(not environment(x) for x in test),
            'test_count':len(test),
            'warning':'Constant-false baseline also solves all four test cases; this is not strong generalization evidence.',
            'test_rule_predictions':[{'conditions':list(x),'prediction':rule.predict(x)} for x in test],
            'backward_pairs_for_negative_outcome':rule.backward(False),
            'limits':['teacher_rule_used_only_in_driver_but_human_hypothesis_class_encodes_strong_prior',
                      'selected_query_not_counted_as_unseen_test',
                      'four_remaining_test_cases_all_negative',
                      'tiny_logistic_model_not_language_model',
                      'no_independent_real_world_generalization_or_causal_proof',
                      'no_new_optimizer_or_learned_query_policy'],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/learned_condition_probe.py']}}
    path=ROOT/'evaluation/LEARNED_CONDITION_PROBE.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Rule candidates:',before_rules,'->',report['after_rules'])
    print('Query:',query,'observed:',outcome,'numeric score:',query_before['numeric_score_uncalibrated'],'->',after.score(query))
    for key in ('test_before','test_after'):
        print(key,sum(row['prediction']==row['actual'] for row in report[key]),'/',len(test))
    print('Numeric weights:',after.weights,'bias:',after.bias)


if __name__=='__main__':
    main()
