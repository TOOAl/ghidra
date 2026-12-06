#!/usr/bin/env python3
"""Context phrase alignment and risk decisions; not independent translation review."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from brain_engine.learning_lab import digest

CONTEXTS=[
[('R is one fixed record version,','R은 하나의 고정된 기록 버전이다'),('not different revisions.','서로 다른 수정본이 아니다 — 부정 범위'),('C is a field containing a single temperature value.','C는 하나의 온도값을 담는 필드다 — containing이 field를 수식')],
[('The statements concern record contents','두 문장은 기록 내용을 다룬다'),('for different measurement times.','서로 다른 측정 시각에 대한 — for는 내용과 측정 시각 관계'),('Neither constant actual temperature nor measurement accuracy is given.','실제 온도의 일정성도 측정 정확성도 주어지지 않았다 — neither/nor는 둘 모두 미제공')],
[('Two utterances were collected separately.','두 발화를 따로 수집했다 — 수동태'),('Their referents, versions, environments, times, and criteria for running','그 발화들의 지시 대상·버전·환경·시점·실행 판정 기준은'),('are not supplied.','제공되지 않는다'),('No shared conversation is specified.','공유된 대화라는 조건은 명시되지 않았다 — 공유 대화가 실제로 없다는 확정과 구별')],
[('U and J each denote a single run and termination event.','U와 J는 각각 하나의 실행과 종료 이벤트를 가리킨다 — 대응 관계는 아래 위험 메모 참고'),('C is one raw code collected in the same way,','C는 동일한 방식으로 수집한 하나의 원시 코드다'),('not a mixture of wrapper, child, aggregate, or signal-converted statuses.','래퍼·자식·집계·시그널 변환 상태를 섞은 것이 아니다 — 부정 및 열거 범위')],
[('Both statements refer to the same Sujin','두 문장은 같은 수진을 가리킨다 — refer to의 대상'),('at the same comparison time.','같은 비교 시점에 — at은 시간 기준'),('The first is explicitly figurative','첫 문장은 명시적으로 비유적이다'),('and is not a statement about hair color.','그리고 머리카락 색에 관한 진술은 아니다 — about은 진술 주제')],
[('The same binary color-classification criterion','동일한 이진 색 분류 기준이'),('applies to the same photo version, person, and set of hair strands.','같은 사진 버전·인물·머리카락 가닥 집합에 적용된다 — applies to의 대상 목록')],
[('These are separately collected utterances.','이것들은 따로 수집한 발화다'),('Speakers, referents, utterance dates and time zones, employers or workplaces, shifts, criteria for going to work, and negation scope','화자·지시 대상·발화 날짜와 시간대·고용주 또는 근무지·근무 회차·출근 기준·부정 범위는'),('are not supplied.','제공되지 않는다'),('Omitted items are not assumed identical.','누락된 항목들이 동일하다고 가정하지 않는다 — 다르다고 단정하는 것도 아님')],
[('S is one shift starting on March 2, 2025,','S는 2025년 3월 2일에 시작하는 하나의 근무 회차다 — starting의 수식 대상은 shift'),('in time zone Z','시간대 Z 기준 — 시간 기준'),('at workplace L of employer W.','고용주 W의 근무지 L에서의 — at은 장소, of는 관계'),('Both statements use the same attendance criterion','두 문장은 같은 출근 기준을 사용한다'),('at the same assessment time.','같은 판정 시점에')],
[('R has the same version and scope.','R은 같은 버전과 적용 범위를 가진다'),('A is read as an exceptionless factual condition.','A를 예외 없는 사실 조건으로 읽는다 — as는 해석의 자격'),('Prior approval precedes the transfer,','사전 승인은 전송에 앞선다'),('and validity is assessed at that transfer time.','유효성은 그 전송 시점에서 평가한다'),('If an actual exemption exists,','실제 면제가 있다면 — 조건이지 면제의 존재 단정은 아님'),('the universal condition in A must be reconsidered.','A 안의 전칭 조건을 재검토해야 한다 — must와 in의 범위')],
[('Both statements use the same R and definitions of approval and timing.','두 문장은 같은 R 및 승인·시간에 관한 정의를 사용한다'),('X’s compliance with R is not given.','X의 R 준수 여부는 주어지지 않았다 — 미준수의 단정이 아님'),('No converse rule saying approval is sufficient for compliance is supplied.','승인이 준수에 충분하다는 역방향 규칙은 제공되지 않는다 — 충분조건과 필요조건 구분')],
[('The same set of balls and criterion for red','동일한 공 집합과 빨강 판정 기준이'),('apply at the same time.','같은 시점에 적용된다'),('Persistence of the contents at other times is not given.','다른 시점에도 내용물이 유지되는지는 주어지지 않았다 — 바뀌었다는 단정은 아님')],
[('The set of balls and criterion for red are the same.','공 집합과 빨강 판정 기준이 동일하다'),('The total number of balls is not given.','전체 공 수는 주어지지 않았다'),('At least one does not mean only some.','적어도 하나는 일부만을 뜻하지 않는다 — not의 범위')]
]

RISKS={
 'B04-r1':{'status':'wording_revision_required','finding':'U and J each denote a single run and termination event는 each가 두 항목에 각각 실행과 이벤트 둘 다를 대응시키는 것으로도 읽힐 수 있다. 한국어의 “각각 하나의 실행과 하나의 종료 이벤트”와 명확성이 다르다.',
           'proposal_en':'U denotes one run, and J denotes one termination event in that run.',
           'proposal_ko':'U는 하나의 실행을 가리키고, J는 그 실행 안의 하나의 종료 이벤트를 가리킨다.',
           'impact':'명시적 일대일 대응으로 수정 제안. 이벤트가 U 안에 속함도 명시하므로 원문과 동일하다고 자동 승인하지 않는다.'},
 'B05-r1':{'status':'separate_semantics_and_cue_tests','finding':'mind goes blank의 정신 상태 의미는 사전 발췌로 뒷받침되지만 한국어 색 단서와 영어 blank의 단서는 동일하지 않다.',
           'proposal_en':None,'proposal_ko':None,
           'impact':'의미 기반 해석과 색 어휘 표면 간섭을 별도 과제로 분리할 필요. white를 기계적으로 삽입하지 않고 r1은 그대로 둔다.'},
 'B06-r1':{'status':'classification_mapping_required','finding':'이진 분류라고만 해도 미분류/오류/미관측을 별도 상태로 허용하는지 읽는 사람이 확신하지 못할 수 있다. not classified가 다른 색 판정인지 미분류인지 확인 필요.',
           'proposal_en':'Every strand in the specified set has been assigned exactly one of two labels, white or non-white. No strand is unclassified.',
           'proposal_ko':'지정 집합의 모든 가닥에는 흰색 또는 비흰색 중 정확히 하나의 라벨이 부여되어 있으며 미분류 가닥은 없다.',
           'impact':'미분류/관측 불확실성을 가정으로 제외하는 새 조건이다. 실제 색의 진실성을 보증하지 않으며 다른 색 어휘를 성급히 등치하지 않는다.'},
 'B07-r1':{'status':'language_specific_cue_review','finding':'He는 대명사의 성별 단서를 가지며 한국어 “그”와 모든 문맥에서 동등하다고 하지 않는다. 날짜·직장·부정 범위도 미명시다.',
           'proposal_en':None,'proposal_ko':None,
           'impact':'지시 대상 미확인 과제와 성별 단서 효과를 분리한다. 대명사를 바꾸면 또 다른 과제가 되므로 자동 수정하지 않는다.'},
 'B09-r1':{'status':'state_time_exception_review','finding':'has의 일반 사전 의미만으로 승인 사건/상태를 확정하지 않는다. 문장 구조·명사구·전송 시점 문맥을 함께 읽어 상태로 해석했다.',
           'proposal_en':None,'proposal_ko':None,
           'impact':'승인 획득·유효성·취소 발효·면제 범위를 현실 규정/이력과 별도 대조. 실제 면제가 있으면 예외 없는 전칭 전제부터 재검토.'},
 'B10-r1':{'status':'inference_direction_review','finding':'승인 보유에서 준수를 결론내리는 역추론과 A→B 중립은 다른 질문. has는 이 문맥의 본동사이며 has received와 구조가 다르다.',
           'proposal_en':None,'proposal_ko':None,
           'impact':'사전의 have에 수령/활동 등 다른 용법도 있다. have=항상 보유라는 규칙을 만들지 않는다. 실제 사례의 승인 대상/시점과 다른 준수 요건 확인 필요.'}
}

SOURCES=[
 {'id':'D01','url':'https://dictionary.cambridge.org/dictionary/learner-english/blank',
  'review_level':'official_dictionary_search_excerpt_only',
  'supports':'mind goes blank가 갑자기 기억하거나 생각하지 못하는 경우라는 풀이.',
  'does_not_prove':'한국어 비유와 영어의 번역 난도 동등성, 문항의 라벨, 실제 수진의 상태'},
 {'id':'D02','url':'https://dictionary.cambridge.org/grammar/british-grammar/have',
  'review_level':'official_grammar_search_excerpt_only',
  'supports':'have는 본동사/조동사로 사용되며 보유뿐 아니라 사건/활동 등 여러 용법이 있음.',
  'does_not_prove':'개별 has approval 문장의 승인 기준 시점·유효성·번역을 자동 결정'},
 {'id':'D03','url':'https://dictionary.cambridge.org/dictionary/english/have',
  'review_level':'official_dictionary_search_excerpt_only',
  'supports':'have의 보유 및 수령/허용 등 다의성.',
  'does_not_prove':'have를 언제나 보유 또는 언제나 수령으로 번역해야 한다는 규칙'}
]


def build(source):
    if len(source['cases'])!=12: raise ValueError('Expected 12 cases')
    entries=[]
    for c,segments in zip(source['cases'],CONTEXTS):
        if ' '.join(en for en,ko in segments)!=c['texts']['en']['context']:
            raise ValueError(c['id']+': context phrase mismatch')
        entries.append({'id':c['id'],'source_content_digest':c['content_digest'],
                        'segments':[{'en':en,'ko_gloss':ko} for en,ko in segments],
                        'risk':RISKS.get(c['id'],{'status':'no_new_issue_in_self_check_not_approval','finding':'이번 자체 점검에서 새 문제를 추가 식별하지 못함. 기존 검증 필요 항목과 한계는 유지.', 'proposal_en':None,'proposal_ko':None,'impact':'기존 반례 점검·현실 증거 요구·독립 번역 검토가 여전히 필요.'})})
    return {'schema':1,'source_digest':digest(source),'scope':'Assistant self-check of context segments and targeted risk proposals. No source revision, independent approval, inference, or training.',
            'sources':SOURCES,'entries':entries}


def render(source,report):
    lines=['# r1 문맥 구절 대응 및 고위험 항목 추가 점검','',
           '> 문맥 12개의 구절 대응을 추가했습니다. assistant 자체 점검이며 독립 검토나 승인 완료가 아닙니다.','',
           '## 결과와 한계','',
           '- 문맥 영어 12개 모두 구절 재조합이 원문과 정확히 일치합니다. 앞선 A/B 24문장 점검과 합쳐 36개 텍스트 단위의 단어 보존을 점검했습니다. 텍스트 단위 하나가 여러 문장일 수 있습니다.',
           '- 새 문제: B04의 each 대응 범위가 모호할 수 있습니다. B06은 분류 완료/미분류 처리 조건을 더 명확히 할 필요가 있습니다.',
           '- 수정 제안은 별도 기록만 했습니다. r1 문맥·라벨·승인·기존 문서 원문은 변경하지 않았습니다.',
           '- Cambridge 공개 검색 발췌로 mind goes blank와 have의 용법을 확인했습니다. 사전 전문 완독·번역 전체 검증은 아닙니다.',
           '- 자동 검사는 문자 대응/출처 연결/승인 보존을 확인합니다. 한국어 자연스러움·모든 해석·사실 진위는 보증하지 않습니다.','']
    for c,e in zip(source['cases'],report['entries']):
        r=e['risk'];lines += [f"## {c['id']}",'',f"**수정안 한국어 문맥:** {c['texts']['ko']['context']}",'',
                             '| 영어 구절 | 한국어 대응·의미 관계 |','|---|---|']
        lines += [f"| {s['en']} | {s['ko_gloss']} |" for s in e['segments']]
        lines += ['',f"- 상태: `{r['status']}`",f"- 발견/한계: {r['finding']}",f"- 판단 영향: {r['impact']}"]
        if r['proposal_en']:
            lines += [f"- 영어 명료화 제안: {r['proposal_en']}",f"- 한국어 명료화 제안: {r['proposal_ko']}",'- 위 문장은 미승인 제안이며 원문으로 교체하지 않았습니다.']
        lines += [f"- 원본 수정안 식별: `{e['source_content_digest']}`",'']
    lines += ['## 참고 발췌의 적용 범위','']
    for s in report['sources']:
        lines += [f"### {s['id']}",s['url'],f"- 확인 수준: {s['review_level']}",f"- 뒷받침하는 범위: {s['supports']}",f"- 증명하지 않는 것: {s['does_not_prove']}",'']
    lines += ['## 후속 단계','',
              'B04·B06 제안을 별도 r2로 적용할지 결정하고, 적용한다면 추가 조건과 과제 변경을 다시 대조해야 합니다. 사전 용례는 자동 정답·번역 승인 대신 보조 근거입니다. 실제 규정·기록 검증은 자료가 있을 때 수행하며 현재는 가상 사례입니다.','']
    return '\n'.join(lines)


def main():
    source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
    report=build(source)
    paths=[ROOT/'evaluation/bilingual_context_instructions_audit.json',ROOT/'evaluation/BILINGUAL_CONTEXT_INSTRUCTIONS_AUDIT.md']
    if any(p.exists() for p in paths): raise SystemExit('Refusing to overwrite a versioned audit.')
    paths[0].write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    paths[1].write_text(render(source,report))
    print(paths[1])


if __name__=='__main__': main()
