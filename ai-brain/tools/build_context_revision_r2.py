#!/usr/bin/env python3
"""Two explicit r2 deltas, not a silent rewrite or approval of the r1 dataset."""
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from brain_engine.learning_lab import digest


def content_digest(proposal):
    return digest({k:v for k,v in proposal.items() if k not in ('content_digest','review')})


def build(source,audit):
    if audit['source_digest']!=digest(source):
        raise ValueError('Audit source mismatch; re-review required')
    parents={c['id']:c for c in source['cases']}
    risks={e['id']:e['risk'] for e in audit['entries']}
    proposals=[]
    for id in ('B04-r1','B06-r1'):
        p=parents[id];risk=risks[id];texts=copy.deepcopy(p['texts'])
        if id=='B04-r1':
            texts['ko']['context']='U는 하나의 실행을 가리키고, J는 그 실행 안의 하나의 종료 이벤트를 가리킨다. C는 동일한 수집 방식의 단일 원시 코드이며 래퍼·자식·집계·시그널 변환 상태와 섞지 않는다.'
            texts['en']['context']='U denotes one run, and J denotes one termination event in that run. C is one raw code collected in the same way, not a mixture of wrapper, child, aggregate, or signal-converted statuses.'
            change='each의 대응 범위를 명시적 두 절로 바꾸고 J가 U 안에 속함을 명시했다. 원래 의도를 명료화한 제안이며 동일성 증거를 확인한 것은 아니다.'
            counter='서로 다른 실행이나 자식 프로세스의 코드를 비교하는 예는 여기서 명시한 동일 이벤트 가정을 바꾼다. 문장 내용이 실제로 맞는지는 원시 로그 연결 검증이 필요하다.'
        else:
            texts['ko']['context']=p['texts']['ko']['context']+' 지정 집합의 모든 가닥에는 흰색 또는 비흰색 중 정확히 하나의 라벨이 부여되어 있으며 미분류 가닥은 없다.'
            texts['en']['context']=p['texts']['en']['context']+' Every strand in the specified set has been assigned exactly one of two labels, white or non-white. No strand is unclassified.'
            change='라벨 부여가 전부 완료됐다는 조건을 새로 추가했다. 이진 기준만 명시한 r1보다 강한 가정이며 미분류·미관측 상태를 제외한다.'
            counter='미분류 가닥이 있는 예는 새 완료 조건을 위반하므로 r2 안의 반례가 아니다. 실제 사진의 색이 라벨과 같은지는 별도 검증이다.'
        c={'id':id.replace('-r1','-r2'),'parent_id':id,'parent_content_digest':p['content_digest'],
           'parent_texts':p['texts'],'texts':texts,'candidate_relation':p['candidate_relation'],
           'relation_direction':'A_to_B','change_reason':risk['finding'],
           'added_or_clarified_assumptions':change,'counterexample_boundary':counter,
           'preserved':'A/B 문장은 두 언어 모두 그대로 유지. 같은 범위의 긍정/부정이 충돌한다는 조건부 관계 후보 유지.',
           'verification':copy.deepcopy(p['verification']),
           'review_scope':'새 문맥 전체와 A/B를 함께 검토해야 한다. 조건 추가는 현실 사실의 확인이 아니다.',
           'training_allowed':False,'independent_holdout':False}
        c['content_digest']=content_digest(c)
        c['review']={'status':'pending_human','reviewer':None,'label':None,'translation':None,
                     'approved_content_digest':None,'inherited_approval':False}
        proposals.append(c)
    b05=parents['B05-r1']
    return {'schema':4,'status':'two_delta_proposals_not_approved',
            'parent_dataset_digest':digest(source),'audit_digest':digest(audit),
            'scope':'Only B04/B06 receive r2 wording. Other ten r1 cases remain unchanged and unapproved. Existing scorers reject this schema.',
            'proposals':proposals,
            'b05_context_review':{
                'source_id':b05['id'],'source_content_digest':b05['content_digest'],
                'source_texts':b05['texts'],
                'context_evidence':'A explicitly says the expression is a metaphor for being unable to think. The r1 context explicitly excludes a hair-color assertion.',
                'contextual_translation':'이 명시된 상황에서는 My mind went blank를 머리가 하얘졌다/아무 생각도 나지 않았다로 대응시킬 수 있다는 분석 초안이다.',
                'do_not_infer':'white라는 표면 단어가 없다는 이유만으로 오역 판정하지 않는다. blank=white라는 단어별 등식도 만들지 않는다.',
                'missing_context_boundary':'명시된 비유 설명을 지운 변형이라면 실제 앞뒤 발화·상황·화자 의도를 다시 확인해야 한다. 없는 대화 장면을 만들어 근거로 삼지 않는다.',
                'remaining_risk':'의미 대응 가능성이 색 단서·어조·평가 난도의 동등성을 증명하지 않는다. 머리가 비었다는 표현은 비하로도 읽힐 수 있어 별도 주의.',
                'action':'No wording replacement; no inherited approval; assistant context analysis only.'}}


def render(data):
    lines=['# r2 명료화 수정안 — B04·B06 및 B05 문맥 대조','',
           '> 두 문항의 별도 수정안입니다. 전체 12문항을 승인하거나 r1을 교체한 문서가 아닙니다.','',
           '## 적용 범위','',
           '- B04/B06만 r2 제안으로 작성. 다른 10개 문항은 r1을 유지합니다.',
           '- r1의 사용자 의견과 승인 상태는 보존하고 새 문맥에 승인 상속하지 않습니다.',
           '- schema 4이며 기존 채점 도구에는 입력할 수 없습니다. 모델 학습·추론·현실 검증은 하지 않았습니다.',
           '- 전체 문맥을 먼저 읽고 구절 해석과 번역을 대조하는 원칙을 적용했습니다. 자동 의미 보존 증명이나 독립 검토는 아닙니다.','']
    for c in data['proposals']:
        lines += [f"## {c['id']}",'',f"**문제:** {c['change_reason']}",'',
                  '| 언어 | r1 문맥 | r2 문맥 |','|---|---|---|']
        for lang in ('ko','en'):
            lines += [f"| {lang} | {c['parent_texts'][lang]['context']} | {c['texts'][lang]['context']} |"]
        lines += ['', '**A/B는 변경 없음**']
        for lang in ('ko','en'):
            for part in ('a','b'):
                lines += [f"- {lang} {part.upper()}: {c['texts'][lang][part]}"]
        lines += ['',f"- 추가/명료화한 가정: {c['added_or_clarified_assumptions']}",
                  f"- 유지한 것: {c['preserved']}",f"- 반례와 경계: {c['counterexample_boundary']}",
                  f"- A→B 후보: **{c['candidate_relation']}**, 새 문맥 조건 아래 미승인 초안.",
                  '- 현실 검증 필요 증거:']
        lines += ['  - '+x for x in c['verification']['required_evidence']]
        lines += [f"- r1 식별: `{c['parent_content_digest']}`",f"- r2 식별: `{c['content_digest']}`",'']
    n=data['b05_context_review']
    lines += ['## B05 — 문맥에 따른 의미 대응, 단어 등식 아님','',
              f"- 원문 영어 A: {n['source_texts']['en']['a']}",f"- 한국어 A: {n['source_texts']['ko']['a']}",
              f"- 영어 B: {n['source_texts']['en']['b']}",f"- 한국어 B: {n['source_texts']['ko']['b']}",
              f"- 문맥 근거: {n['context_evidence']}",f"- 의미 대응: {n['contextual_translation']}",
              f"- 피할 추론: {n['do_not_infer']}",f"- 문맥 부족 변형의 처리: {n['missing_context_boundary']}",
              f"- 남은 위험: {n['remaining_risk']}",'- 원문/r1 표현은 바꾸지 않았고 번역·라벨 최종 승인도 하지 않았습니다.','',
              '## 다음 검토의 종료 조건','',
              '- 새 문맥에 빠진 대상·부정·수량·시점이 없는지 한·영 대응을 확인하고, 새 가정에 동의하는지 별도로 검토합니다.',
              '- 미분류 상태나 다른 실행을 일부러 넣은 변형은 새 조건 밖의 과제로 구분합니다. 이를 원래 조건의 반례라고 집계하지 않습니다.',
              '- 문구가 명료해진 것과 사람/모델이 실제로 더 잘 이해하는 것은 다릅니다. 난도나 성능 향상은 아직 측정하지 않았습니다.', '']
    return '\n'.join(lines)


def main():
    source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
    audit=json.loads((ROOT/'evaluation/bilingual_context_instructions_audit.json').read_text())
    result=build(source,audit)
    paths=[ROOT/'evaluation/bilingual_context_revision_r2.json',ROOT/'evaluation/BILINGUAL_REVISION_R2.md']
    if any(p.exists() for p in paths):raise SystemExit('Refusing to overwrite a versioned revision.')
    paths[0].write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    paths[1].write_text(render(result))
    print(paths[1])


if __name__=='__main__':main()
