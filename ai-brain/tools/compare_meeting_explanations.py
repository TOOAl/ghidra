#!/usr/bin/env python3
"""Public authored contrast checks; consistency checks are not semantic certification."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.meeting_explanation import explain_meeting

TEXT = '가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
REF = {'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic-fixture'}


def compare():
    inputs = [('exact', TEXT, None),
              ('approximate', TEXT.replace('30분','30분 정도'), None),
              ('reference', TEXT, REF),
              ('reference_changed', TEXT, {**REF,'local_date':'2026-11-09'}),
              ('participant_changed', TEXT.replace('가상인물 A','가상인물 B'), None),
              ('unsupported', TEXT + ' 단, 다른 날일 수도 있어요.', None)]
    cases = {key:{'input':text,'date_reference':reference,
                  'output':explain_meeting(text,date_reference=reference)}
             for key,text,reference in inputs}
    def words(key):
        return cases[key]['output']['explanation']['text']
    def facts(key):
        return cases[key]['output']['analysis']['asserted_conditions']
    checks = {
        'exact_not_weakened': '회의 길이는 30분으로' in words('exact') and '30분 정도' not in words('exact'),
        'approximation_retained': '30분 정도' in words('approximate') and '시간 차이는 확인되지 않았습니다' in words('approximate'),
        'no_date_without_reference': 'date_under_supplied_reference' not in facts('exact') and '실제 날짜를 정하지 않았습니다' in words('exact'),
        'reference_change_visible': '2026-11-09입니다' in words('reference') and '2026-11-10입니다' in words('reference_changed'),
        'reference_still_conditional': all('적용하면' in words(key) and '검증하지 않았습니다' in words(key) for key in ('reference','reference_changed')),
        'participant_change_visible': '가상인물 B' in words('participant_changed') and '가상인물 A' not in words('participant_changed'),
        'no_owner_invention': all('누구의 일정을 확인해야 하는지' in words(key) for key in cases if key != 'unsupported'),
        'unsupported_does_not_reuse_old_facts': cases['unsupported']['output']['analysis']['asserted_conditions'] == {} and '13:00' not in words('unsupported'),
        'no_execution': all(not item['output']['analysis']['execution_authorized'] and not item['output']['explanation']['execution_performed'] for item in cases.values())}
    return {'status':'public_development_consistency_comparison', 'checks':checks, 'cases':cases,
            'human_naturalness_review':'pending_user','human_meaning_review':'pending_user',
            'independent_semantic_accuracy':None, 'user_comprehension_measured':False,
            'generalization_or_learning_proven':False}


def main():
    report=compare()
    report['provenance']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__),ROOT/'brain_engine/meeting_explanation.py',ROOT/'brain_engine/meeting_semantics.py']}
    (ROOT/'evaluation/MEETING_PARTICIPANT_EXPLANATION_CONTRAST.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    first=report['cases']['exact']
    review='# 설명 검토 1 — 사용자 검토 전\n\n작성자가 만든 개발 문장입니다. 아래 설명은 실제 explain_meeting 출력입니다.\n\n> '+first['input']+'\n\n'+first['output']['explanation']['text']+'\n\n## 검토 질문\n\n이 설명에서 원문과 뜻이 달라졌거나, 무엇을 확인하라는 것인지 이해하기 어려운 부분이 있나요?\n'
    (ROOT/'evaluation/MEETING_PARTICIPANT_FIRST_REVIEW.md').write_text(review,encoding='utf-8')
    for key,value in report['checks'].items():
        print(key, 'PASS' if value else 'FAIL')
    if not all(report['checks'].values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
