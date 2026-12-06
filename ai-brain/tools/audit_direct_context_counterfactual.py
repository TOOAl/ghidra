#!/usr/bin/env python3
"""Development-only situated counterfactuals; no independent language labels."""
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_negation_scope_trial import rows
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.direct_assertion_guard import predict_direct_clause


def claims(speaker,listener,attribution='direct',event=None,conflict=False):
    values=[('speaker',speaker,'author_scenario'),('listener',listener,'author_scenario'),
            ('utterance_attribution',attribution,'author_scenario')]
    if event is not None:values.append(('actual_help_occurred',event,'unverified_assertion'))
    if conflict:values.append(('speaker','다른 사람','contradictory_note'))
    return [{'variable':k,'value':v,'source':src} for k,v,src in values]


def case(text,situation):
    return {'utterance':text,'target_event_id':'e1',
            'events':[{'event_id':'e1','span':text,'attribution':'direct','source':'unverified_author_label'}],
            'claims':situation}


def audit():
    model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
    model.fit(rows())
    sentences=('내가 동생을 도왔다.','네가 동생을 도왔다.')
    results=[]
    for text in sentences:
        for label,situation in (
                ('original',claims('하린','준호')),
                ('swapped_names',claims('준호','하린')),
                ('quoted',claims('하린','준호','quoted')),
                ('unknown',claims('하린','준호','unknown')),
                ('conflicting_speaker',claims('하린','준호',conflict=True)),
                ('world_claim_true',claims('하린','준호',event=True)),
                ('world_claim_false',claims('하린','준호',event=False))):
            p=predict_direct_clause(model,case(text,situation))
            results.append({'utterance':text,'change':label,'status':p['status'],
                            'referent':p['referent'],'state':p['state'],
                            'world_occurrence_output':p['actual_help_occurred'],
                            'reason':p.get('reason')})
    return {'origin':'author_counterfactual_development_not_independent',
            'model_installed':False,'total':len(results),'rows':results}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
