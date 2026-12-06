#!/usr/bin/env python3
"""Assistant draft audit: token coverage plus bounded hand-formalized logic.

No model inference. Coverage is NOT translation correctness. Formalizations are
assumptions, not automatically derived from text or independently validated.
"""
from itertools import product
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import digest

# Segments join with one space to exactly reproduce each English A/B sentence.
# Korean entries are glosses, not polished stand-alone sentences.
ALIGNMENTS = [
([
 ('Field C in record R','기록 R의 필드 C는 — in은 기록 내부의 필드 관계'),
 ('states exactly 20°C.','정확히 20°C라고 적혀 있다 — exactly·단위 보존')],
 [('The very same field C','바로 그 동일 필드 C는'),
 ('in the same record R','같은 기록 R의 — 기록 버전은 별도 문맥에서 고정'),
 ('states exactly 25°C.','정확히 25°C라고 적혀 있다')]),
([
 ('Fixed record R1 states that','고정된 기록 R1에는 다음 내용이 적혀 있다 — that은 내용절 연결'),
 ('the measured temperature of room A','방 A의 측정 온도가 — of는 온도와 방 관계'),
 ('at 9 a.m.','오전 9시의 — 현재 문장에서는 measured temperature와 연결'),
 ('is exactly 20°C.','정확히 20°C라고')],
 [('Fixed record R2 states that','고정된 기록 R2에는 다음 내용이 적혀 있다'),
 ('the measured temperature of room A','방 A의 측정 온도가'),
 ('at 10 a.m.','오전 10시의 — 측정 시각 관계'),
 ('on the same day','같은 날의 — 날짜 관계'),
 ('in the same time zone','같은 시간대 기준 — 시간 기준 관계'),
 ('is exactly 25°C.','정확히 25°C라고')]),
([('This program','이 프로그램은 — 지시 대상 미확인'),('runs.','실행된다 — 시작/작동/가능성의 기준 미지정')],
 [('This program','이 프로그램은 — 같은 표면 표현이 동일 대상을 보증하지 않음'),('does not run.','실행되지 않는다 — 실행의 부정')]),
([
 ('In run U in environment E,','환경 E의 실행 U에서 — 환경과 실행 관계'),
 ('raw exit code C','원시 종료 코드 C는'),
 ('for termination event J','종료 이벤트 J에 대한 — 코드와 이벤트 연결'),
 ('of process Q','프로세스 Q의 — 이벤트 주체'),
 ('of version 1 of program P','프로그램 P의 버전 1의 — 프로세스와 버전 연결'),
 ('was 0.','0이었다')],
 [('The same raw exit code C','동일한 원시 종료 코드 C는'),
 ('for that very termination event J','바로 그 종료 이벤트 J에 대한'),
 ('of process Q','프로세스 Q의'),
 ('in the same run U and environment E','같은 실행 U 및 환경 E에서의'),
 ('was not 0.','0이 아니었다')]),
([
 ('Sujin said','수진은 말했다'),
 ('“My mind went blank”','“갑자기 생각이 나지 않았다”라고 — 관용 의미, white가 있는 것은 아님'),
 ('as a metaphor','비유로서 — as는 역할'),
 ('for being unable to think.','생각할 수 없는 상태를 나타내는 — for는 비유 내용 연결')],
 [('Sujin','수진은'),('has black hair.','검은 머리카락을 가지고 있다')]),
([
 ('In photo F,','사진 F에서 — 관측/분류 범위'),
 ('all of Sujin’s hair strands','수진의 머리카락 가닥 모두는'),
 ('are classified as white.','흰색으로 분류된다 — as는 분류 결과')],
 [('In the same photo F,','같은 사진 F에서'),
 ('at least one of Sujin’s hair strands','수진의 머리카락 가닥 중 적어도 하나는'),
 ('is not classified as white.','흰색으로 분류되지 않는다 — 분류 진술의 부정')]),
([('He','그는 — 인물 미확인'),('went to work','출근했다 — to는 향하는 곳과 연결, 직장 미특정'),('today.','오늘 — 발화 날짜/시간대 의존')],
 [('He','그는 — 인물 미확인'),('did not go to work','출근하지 않았다 — 특정/모든 근무인지 문맥 확인'),('today.','오늘 — 날짜 동일성 미확인')]),
([('Employee M','직원 M은'),('met the attendance criterion','출근 기준을 충족했다'),('for shift S.','근무 S에 대한 — for는 적용 대상')],
 [('The same employee M','같은 직원 M은'),('did not meet','충족하지 않았다'),
 ('the same attendance criterion','동일한 출근 기준을'),('for that very shift S.','바로 그 근무 S에 대한')]),
([
 ('Every transfer','모든 전송은'),('that complies with rule R','규칙 R을 준수하는 — that 이하가 전송 범위를 한정, with는 준수 대상'),
 ('has valid prior approval','유효한 사전 승인을 보유한다 — 획득 사건과 구분'),
 ('at the time of that transfer.','해당 전송 시점에 — at은 유효 상태의 기준 시점, of는 그 전송과의 관계')],
 [('Transfer X','전송 X는'),('complies with rule R','규칙 R을 준수한다'),
 ('but has no valid prior approval','그러나 유효한 사전 승인을 보유하지 않는다'),
 ('at the time of X’s transfer.','X의 전송 시점에')]),
([
 ('Every transfer','모든 전송은'),('that complies with rule R','규칙 R을 준수하는 — 대상 범위 한정'),
 ('has valid prior approval','유효한 사전 승인을 보유한다'),('at the time of that transfer.','그 전송 시점에')],
 [('Transfer X','전송 X는'),('has valid prior approval','유효한 사전 승인을 보유한다 — has는 본동사'),
 ('at the time of X’s transfer.','X의 전송 시점에 — 취소/만료 이력은 별도 확인')]),
([
 ('At time t,','시점 t에'),('box B contains at least one ball,','상자 B에는 공이 하나 이상 있다'),
 ('and every ball in box B','그리고 상자 B 안의 모든 공은'),('at that time','그 시점의 — 시간 일치'),('is red.','빨갛다')],
 [('At the same time t,','같은 시점 t에'),('at least one ball in the same box B','같은 상자 B 안의 공 중 적어도 하나는'),('is red.','빨갛다')]),
([('At time t,','시점 t에'),('at least one ball in box B','상자 B 안의 공 중 적어도 하나는'),('is red.','빨갛다')],
 [('At the same time t,','같은 시점 t에'),('every ball in the same box B','같은 상자 B 안의 모든 공은'),('is red.','빨갛다')])
]

NOTES = [
('같은 필드 값을 20과 25로 동시에 두는 반례는 이 형식화에서 없음.', '다른 기록 버전/다른 필드라면 양립 가능하지만 r1 문맥을 바꾼 예다.', '단일 필드의 기록값 분석이며 실제 방 온도 판정이 아니다.'),
('R1=20을 유지하고 R2=25 또는 R2=20을 둘 수 있어 B의 참/거짓이 모두 가능하다.', '온도가 일정하다는 조건만으로 기록의 정확성이 보장되지는 않는다.', '측정 시각과 시간대가 명시됐지만 영어의 긴 수식어 연결은 별도 독립 검토가 필요하다.'),
('대상이 다르면 양립하는 해석, 동일 대상/사건/판정이면 충돌하는 해석이 있다.', '두 표현이 다르게 지시할 수 있다는 사실만으로 실제로 다르다고 확정하지 않는다.', 'undetermined는 정보 부족에 대한 작업용 분류. 객관식 정답을 형식 논리로 인증한 것은 아니다.'),
('같은 원시 필드를 0/비0으로 두는 반례는 이 형식화에서 없음.', '부모/자식·래퍼·재실행 코드의 차이는 r1에서 고정한 동일성 밖의 사례다.', '환경 세부가 현실에서 동일한지 확인하는 능력은 r1이 가정으로 넘긴다. 원시 코드와 OS 상태 구조도 별도 확인.'),
('비유 발언을 유지한 채 검은 머리/다른 머리색을 둘 다 설정할 수 있다.', '비유 조건을 지우면 다른 해석 과제가 되므로 현재 반례로 세지 않는다.', '명시된 비유는 hair color와 독립이라고 사람이 형식화했다. 영어/한국어 색 단서 차이는 남아 있고 경험적 독립 검증은 아니다.'),
('같은 가닥 집합에 모두 분류됨과 하나 이상 미분류됨은 함께 참일 수 없다.', '분류 기준을 바꾸거나 unknown이라는 세 번째 값을 넣으면 새 과제다.', 'not classified as white는 적극적으로 다른 색으로 판정됨과 항상 같지 않다. 이진 기준 문맥이 중요하다. hair strands are classified는 관측 색 자체의 증명이 아니다.'),
('인물/직장/날짜/근무/부정 범위 해석을 바꾸면 양립 또는 충돌이 가능하다.', '다른 직장이라도 부정이 모든 출근에 걸리면 충돌할 수 있다.', 'He의 성별 단서를 한국어 “그”와 동등하다고 자동 승인하지 않는다. 독립 발화 조건을 추가한 과제다.'),
('동일 기준 충족과 미충족은 함께 참일 수 없다.', '다른 근무 회차·기준·판정 시점이면 r1의 동일성 조건을 바꾸는 예다.', '출근을 기준 충족으로 바꿔 자연어 의미를 좁혔다. 기준이 명료한지 현실 자료로 확인해야 한다.'),
('준수→승인을 유지하면 X가 준수하면서 미승인이라는 B는 성립 불가다.', '합법적 면제가 있으면 예외 없는 A의 적용 범위를 바꾸는 사례다. 자동 양립 처리하지 않는다.', 'prior가 승인 부여 사건의 선행성을 말하고 valid는 전송 시점 상태를 말한다. 실제 규정·취소 이력은 미확인.'),
('A를 만족하며 X가 미준수·미승인인 경우와 X가 승인된 경우가 둘 다 가능하다.', 'X 준수를 추가하면 B가 따라오지만 전제를 추가한 변형이다.', '원래 A→B 중립과 A+B로 X 준수를 결론내리는 역추론 문제를 구분. received로 바꾸면 사건/상태가 달라진다.'),
('존재+전체 빨강이면 하나 이상 빨강. 원래 조건 안의 반례는 이 형식화에서 없음.', '존재 조건을 빼거나 다른 시점의 집합을 쓰면 원래 과제가 아니다.', '모든 색 판정을 참/거짓으로 둔 작은 세계만 검사한다. 관측 불확실성·복합색은 별도다.'),
('빨간 공 하나만 있으면 B 참, 빨간 공과 파란 공이면 B 거짓. 두 경우 모두 A 참.', '정확히 한 공만 존재한다는 조건을 더하면 함의로 바뀐다.', '다른 색의 가능성과 실제 존재를 구분. 같은 시점으로 고정하여 중간 변화 검사는 제외했다.')
]


def relation_from_worlds(worlds):
    selected = [(w,a,b) for w,a,b in worlds if a]
    if not selected:
        raise ValueError('No worlds satisfy A; vacuous test rejected')
    true = [w for w,a,b in selected if b]
    false = [w for w,a,b in selected if not b]
    label = 'neutral' if true and false else ('entailment' if true else 'contradiction')
    return {'relation':label,'a_true_worlds':len(selected),
            'b_true_witness':true[0] if true else None,'b_false_witness':false[0] if false else None}


def formal_probe(parent):
    worlds = []
    if parent in ('B03','B07'):
        return {'status':'not_formalized','reason':'Missing referent/scope; no unique proposition supplied.'}
    if parent == 'B01':
        worlds = [({'field_c':v},v==20,v==25) for v in (0,20,25)]
    elif parent == 'B02':
        worlds = [({'r1':a,'r2':b},a==20,b==25) for a,b in product((20,25),repeat=2)]
    elif parent == 'B04':
        worlds = [({'raw_c':v},v==0,v!=0) for v in (0,1,2)]
    elif parent == 'B05':
        worlds = [({'explicit_metaphor':m,'black_hair':h},m,h) for m,h in product((False,True),repeat=2)]
    elif parent in ('B06','B11','B12'):
        for n in range(4):
            for values in product((False,True),repeat=n):
                w = {'members': list(values),'true_means':'white_classified' if parent=='B06' else 'red'}
                if parent=='B06': a,b=all(values),any(not v for v in values)
                elif parent=='B11': a,b=bool(n) and all(values),any(values)
                else: a,b=any(values),all(values)
                worlds.append((w,a,b))
    elif parent=='B08':
        worlds=[({'met_criterion':v},v,not v) for v in (False,True)]
    elif parent in ('B09','B10'):
        # Two transfers: index 0 is X, each has compliance and approval booleans.
        for cx,ax,cy,ay in product((False,True),repeat=4):
            a=(not cx or ax) and (not cy or ay)
            b=cx and not ax if parent=='B09' else ax
            worlds.append(({'x_complies':cx,'x_approved':ax,'y_complies':cy,'y_approved':ay},a,b))
    else:
        raise ValueError(parent)
    return {'status':'bounded_assistant_formalization',**relation_from_worlds(worlds)}


def build_audit(source):
    entries=[]
    for c,align,note in zip(source['cases'],ALIGNMENTS,NOTES):
        cover={}
        for part,segments in zip(('a','b'),align):
            actual=' '.join(en for en,ko in segments)
            if actual != c['texts']['en'][part]:
                raise ValueError(f"{c['id']} {part}: segmentation mismatch")
            cover[part]=[{'en':en,'ko_gloss':ko} for en,ko in segments]
        probe=formal_probe(c['parent_id'])
        entries.append({'id':c['id'],'source_content_digest':c['content_digest'],
                        'alignment':cover,'probe':probe,
                        'probe_matches_candidate': probe.get('relation')==c['candidate_relation'] if 'relation' in probe else None,
                        'countermodel_note':note[0],'changed_condition_example':note[1],
                        'remaining_risk':note[2], 'review_status':'assistant_self_check_not_independent'})
    if len(entries)!=12 or len(source['cases'])!=12:
        raise ValueError('Expected exactly 12 cases')
    return {'schema':1,'source_digest':digest(source), 'scope':'A/B phrase coverage and bounded hand-formalized logic only. Context sentences are reproduced, not fully phrase-aligned. No inference, training or human approval.', 'entries':entries}


def render(source,audit):
    probed=[e for e in audit['entries'] if e['probe_matches_candidate'] is not None]
    matches=sum(e['probe_matches_candidate'] for e in probed)
    skipped=len(audit['entries'])-len(probed)
    lines=['# 수정안 r1 — 반례·영어 구절 대응 자체 점검','',
           '> assistant의 자체 점검입니다. 독립 검증·사람 승인·번역 무오류 증명이 아닙니다. 원본 수정안을 변경하지 않았습니다.','',
           '## 범위와 관측','',
           '- 영어 A/B 24문장을 구절로 나눠 공백으로 다시 합쳤을 때 원문과 정확히 일치함을 검사했습니다. 단어 보존은 의미 보존과 다릅니다.',
           '- 문맥 문장은 전체를 함께 표시하지만 구절별 대응 검사는 아직 하지 않았습니다.',
           f'- {matches}개 문항에 대해 직접 작성한 작은 유한 세계 형식화의 관계가 후보와 일치했습니다. {skipped}개 정보 부족 문항(B03/B07)은 명제 고정이 안 되어 형식 검사를 하지 않았습니다.',
           '- 세계의 범위·문장과 수식의 연결은 사람이 만든 가정입니다. 모든 현실 반례의 부재를 증명한 것이 아닙니다.',
           '- 특히 B05 색 단서, B06 분류 부정, B07 성별/지시, B09/B10 시간·예외, B04 긴 수식 구조는 추가 검토가 필요합니다.','']
    for c,e in zip(source['cases'],audit['entries']):
        lines += [f"## {c['id']}",'',f"**한국어 문맥:** {c['texts']['ko']['context']}",'',
                  f"**English context:** {c['texts']['en']['context']}",'']
        for part in ('a','b'):
            lines += [f"### {part.upper()} — {c['texts']['en'][part]}",'',
                      f"수정안 한국어: {c['texts']['ko'][part]}",'',
                      '| 영어 구절 | 한국어 직독직해·관계 설명 |','|---|---|']
            lines += [f"| {x['en']} | {x['ko_gloss']} |" for x in e['alignment'][part]]
        lines += ['',f"- **원래 조건 안의 분석:** {e['countermodel_note']}",
                  f"- **조건을 바꾼 경계 사례:** {e['changed_condition_example']}",
                  f"- **남은 위험:** {e['remaining_risk']}"]
        p=e['probe']
        if 'relation' in p:
            lines += [f"- **유한 세계 검사:** `{p['relation']}`, A가 참인 세계 {p['a_true_worlds']}개. 후보 일치: {e['probe_matches_candidate']}.",
                      f"- A 참/B 참 예: `{json.dumps(p['b_true_witness'],ensure_ascii=False)}`",
                      f"- A 참/B 거짓 예: `{json.dumps(p['b_false_witness'],ensure_ascii=False)}`"]
        else:
            lines += ['- **유한 세계 검사:** 미수행. 지시 대상·범위 미지정은 자동 정답 인증 대상이 아님.']
        lines += [f"- 수정안 식별: `{e['source_content_digest']}`",'- 검토 상태: 별도 사람 검토 대기. 현실 검증은 수정안의 증거 목록을 따라 수행해야 함.','']
    return '\n'.join(lines)


def main():
    source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
    audit=build_audit(source)
    paths=[ROOT/'evaluation/bilingual_revision_r1_audit.json',ROOT/'evaluation/BILINGUAL_REVISION_R1_AUDIT.md']
    if any(p.exists() for p in paths):
        raise SystemExit('Refusing to overwrite an audit; create a new version.')
    paths[0].write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    paths[1].write_text(render(source,audit))
    print(paths[1])


if __name__=='__main__':
    main()
