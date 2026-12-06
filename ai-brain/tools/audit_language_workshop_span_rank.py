#!/usr/bin/env python3
"""Read-only gold-span score ranks for exposed authored development probes."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop import LanguageWorkshop
from brain_engine.language_workshop_span_rank import span_rank
from brain_engine.help_inference_snapshot import load_snapshot


def main():
    root=Path(__file__).resolve().parents[1]
    status=LanguageWorkshop(root).status()
    if status['status']!='complete' or not status.get('restored_receipt'):
        raise SystemExit('validated restored receipt required')
    folder=root/'state/language_understanding/workshop_runs'/status['id']
    receipt=json.loads((folder/'result.json').read_text())
    cases=json.loads((root/'state/language_understanding/single_help_trial02/cases.json').read_text())
    dev=[c for c in cases if c['split']=='observed_development']
    probes=json.loads((root/'evaluation/language_forge_counterfactual_dev_20261108.json').read_text())['cases']
    for arm in receipt['conditions']:
        model,_=load_snapshot(folder/arm['snapshot']['filename'])
        rows=[]
        for c in dev:
            for role,question in (('helper',model.helper_question),('recipient',model.recipient_question)):
                rows.append({'case_id':c['case_id'],'role':role,
                             **span_rank(model,c['text'],question,c[role])})
        probe_rows=[]
        for c in probes:
            for role,question in (('helper',model.helper_question),('recipient',model.recipient_question)):
                quote=c[role]
                if not quote or c['text'].count(quote)!=1:
                    raise ValueError('probe quote must occur exactly once: '+c['id'])
                start=c['text'].index(quote)
                probe_rows.append({'case_id':c['id'],'role':role,
                                   **span_rank(model,c['text'],question,[start,start+len(quote)])})
        print(json.dumps({'condition':{k:arm[k] for k in
                          ('state_weight','stop_state_encoder','project_conflict')},
                          'origin':'exposed_authored_development_not_independent',
                          'gold_top1':sum(r['gold_selected'] for r in rows),
                          'total':len(rows),
                          'gold_in_top5':sum(r['gold_rank']<=5 for r in rows),
                          'null_top1':sum(r['null_selected'] for r in rows),
                          'rows':rows,
                          'probe_gold_top1':sum(r['gold_selected'] for r in probe_rows),
                          'probe_gold_in_top5':sum(r['gold_rank']<=5 for r in probe_rows),
                          'probe_null_top1':sum(r['null_selected'] for r in probe_rows),
                          'probe_total':len(probe_rows), 'probe_rows':probe_rows},ensure_ascii=False))


if __name__=='__main__':main()
