#!/usr/bin/env python3
"""Multi-rule public synthetic benchmark with disjoint observation/query/test sets."""
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.learned_condition_probe import ConjunctionLearner, TinyLogisticLearner

STATES=list(product((False,True),repeat=3))


def outcome(name,x):
    if name.startswith('and_'):
        suffix=name[4:]
        return all(x[int(i)] for i in suffix) if suffix!='none' else True
    if name=='or_012': return any(x)
    if name=='xor_01': return x[0]!=x[1]
    if name=='not_0': return not x[0]
    raise ValueError('unsupported rule')


def split(rotation):
    states=STATES[rotation:]+STATES[:rotation]
    return states[:2],states[2:4],states[4:]


def numeric(examples,config):
    model=TinyLogisticLearner()
    model.fit(examples,steps=config['steps'],rate=config['rate'])
    return model


def symbolic(examples):
    model=ConjunctionLearner()
    for x,y in examples: model.observe(x,y)
    return model


def tally(predictions,targets):
    if len(predictions)!=len(targets): raise ValueError('length mismatch')
    return {'correct':sum(p is not None and p==y for p,y in zip(predictions,targets)),
            'wrong':sum(p is not None and p!=y for p,y in zip(predictions,targets)),
            'abstained':sum(p is None for p in predictions),'total':len(targets),
            'positive_targets':sum(targets),'negative_targets':sum(not y for y in targets)}


def scenario(rule,rotation,config):
    initial,pool,test=split(rotation)
    examples=[(x,outcome(rule,x)) for x in initial]
    base_symbolic=symbolic(examples)
    chosen=base_symbolic.choose_query(pool)
    used_fallback=chosen is None
    chosen=chosen if chosen is not None else pool[0]
    fixed=pool[0]
    train={'initial':examples,'fixed_query':examples+[(fixed,outcome(rule,fixed))],
           'candidate_split_query':examples+[(chosen,outcome(rule,chosen))]}
    predictions={}
    details={}
    for mode,data in train.items():
        n=numeric(data,config)
        s=symbolic(data)
        predictions['numeric_'+mode]=[n.score(x)>=0.5 for x in test]
        predictions['symbolic_'+mode]=[s.predict(x)['prediction'] for x in test]
        details[mode]={'numeric_weights':list(n.weights),'numeric_bias':n.bias,
                       'numeric_test_scores_uncalibrated':[n.score(x) for x in test],
                       'symbolic_rule_candidates':[list(c) for c in s.candidates()],
                       'symbolic_inconsistent':not s.candidates()}
        if mode!='initial':
            majority=sum(y for _,y in data)>len(data)/2
            predictions['training_majority_'+mode]=[majority]*len(test)
    predictions['always_false']=[False]*len(test)
    predictions['always_true']=[True]*len(test)
    targets=[outcome(rule,x) for x in test]
    return {'rule':rule,'family':'within_positive_conjunction_class' if rule.startswith('and_') else 'outside_symbolic_rule_class',
            'rotation':rotation,'initial':[{'x':list(x),'y':y} for x,y in examples],
            'query_pool':[list(x) for x in pool], 'fixed_query':list(fixed),
            'candidate_split_query':list(chosen),'candidate_query_used_fallback':used_fallback,
            'evaluation_states':[list(x) for x in test],'targets':targets,
            'mixed_evaluation_labels':len(set(targets))==2,'predictions':predictions,
            'metrics':{name:tally(pred,targets) for name,pred in predictions.items()},'learned_details':details}


def aggregate(rows):
    result={}
    for group in ('all','within_positive_conjunction_class','outside_symbolic_rule_class'):
        selected=[row for row in rows if group=='all' or row['family']==group]
        methods={}
        for row in selected:
            for name,metrics in row['metrics'].items():
                total=methods.setdefault(name,{key:0 for key in metrics})
                for key,value in metrics.items(): total[key]+=value
        result[group]={'scenarios':len(selected),'mixed_label_splits':sum(row['mixed_evaluation_labels'] for row in selected),
                       'pure_label_splits':sum(not row['mixed_evaluation_labels'] for row in selected),
                       'symbolic_inconsistent_after_candidate_query':sum(row['learned_details']['candidate_split_query']['symbolic_inconsistent'] for row in selected),
                       'methods':methods}
    return result


def main():
    path=ROOT/'evaluation/condition_benchmark_protocol.json'
    config=json.loads(path.read_text(encoding='utf-8'))
    rows=[scenario(rule,rotation,config['numeric_training']) for rule in config['rules'] for rotation in range(8)]
    report={'status':'completed_public_synthetic_benchmark','protocol':config,'scenarios':rows,'summary':aggregate(rows),
            'language_or_causal_ability_proven':False,
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [path,Path(__file__),ROOT/'brain_engine/learned_condition_probe.py']}}
    (ROOT/'evaluation/CONDITION_BENCHMARK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for group,summary in report['summary'].items():
        print(group,'scenarios',summary['scenarios'],'mixed',summary['mixed_label_splits'],'pure',summary['pure_label_splits'])
        for method,counts in summary['methods'].items(): print(method,counts)
        print('symbolic inconsistent after query',summary['symbolic_inconsistent_after_candidate_query'])


if __name__=='__main__':
    main()
