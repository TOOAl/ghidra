#!/usr/bin/env python3
"""Paired audit on previous frozen benchmark observations, with no new labels."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.rule_space_review import RuleSpaceReview, rule_tables
from run_condition_benchmark import outcome, tally


def main():
    source=ROOT/'evaluation/CONDITION_BENCHMARK.json'
    original=json.loads(source.read_text(encoding='utf-8'))
    rows=[]
    for old in original['scenarios']:
        # Reuse exactly the original selected observation; no new query budget.
        examples=[(row['x'],row['y']) for row in old['initial']]
        query=old['candidate_split_query']
        examples.append((query,outcome(old['rule'],query)))
        predictions={}
        observations={}
        for mode in ('conjunction','expanded','universal'):
            model=RuleSpaceReview(mode)
            for x,y in examples: model.observe(x,y)
            observations[mode]=[model.predict(x) for x in old['evaluation_states']]
            predictions[mode]=[item['prediction'] for item in observations[mode]]
        assert predictions['conjunction']==old['predictions']['symbolic_candidate_split_query']
        rows.append({'rule':old['rule'],'rotation':old['rotation'],'family':old['family'],
                     'examples':[{'x':list(x),'y':y} for x,y in examples],
                     'evaluation_states':old['evaluation_states'],'targets':old['targets'],
                     'results':observations,
                     'metrics':{mode:tally(pred,old['targets']) for mode,pred in predictions.items()}})
    summary={}
    for group in ('all','within_positive_conjunction_class','outside_symbolic_rule_class'):
        summary[group]={}
        for mode in ('conjunction','expanded','universal'):
            selected=[row['metrics'][mode] for row in rows if group=='all' or row['family']==group]
            summary[group][mode]={key:sum(item[key] for item in selected) for key in selected[0]}
    result={'status':'public_paired_hypothesis_family_audit','scenarios':rows,'summary':summary,
            'candidate_family_sizes':{mode:len(rule_tables(mode)) for mode in ('conjunction','expanded','universal')},
            'limits':['Alternatives hand-selected with knowledge of the published benchmark rule families',
                      'Expanded-family result is not independent out-of-family generalization',
                      'Same observations, one query, same evaluation states as previous benchmark',
                      'Universal mode cannot infer any unobserved truth-table row without assumptions',
                      'No new gradient training, language model or real-world causal validation'],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [source,Path(__file__),ROOT/'brain_engine/rule_space_review.py',ROOT/'tools/run_condition_benchmark.py']}}
    (ROOT/'evaluation/RULE_SPACE_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Candidate family sizes:',result['candidate_family_sizes'])
    for group,methods in summary.items():
        print(group)
        for mode,counts in methods.items(): print(mode,counts)


if __name__=='__main__':
    main()
