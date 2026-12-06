#!/usr/bin/env python3
"""Author synthetic development cases; no model training or world verification."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/scope_diagnostics01'


def build_cases():
    cases = []

    def add(cid, family, text, question, target, status, support=(), refute=(),
            scope='text_internal', pair=None, axis='evidence_change', assumptions=()):
        def spans(quotes):
            return [dict(start=text.index(q), end=text.index(q) + len(q), quote=q) for q in quotes]
        cases.append(dict(
            case_id=cid, source_kind='assistant_synthetic_development',
            source_reference='synthetic:scope_diagnostics01/' + family,
            text=text, question=question, target_proposition=target,
            scope_and_time='가상 사례의 명시된 대상·시점·판단 범위에 한정',
            allowed_background=list(assumptions), evidence_support=spans(support),
            evidence_refute=spans(refute), expected_status=status, textual_status=status,
            alternative_interpretations=[], review_status='pending_independent_review',
            family_id=family, intervention_axis=axis, paired_case_id=pair,
            exposure_history=['assistant 작성·정답 초안 동시 작성; 개발 전용; 독립 평가 금지'],
            judgment_scope=scope,
            verification_requirement='required' if scope == 'both' else 'not_requested',
            world_assessment=dict(status='not_checked', as_of=None, evidence_records=[],
                                  remaining_uncertainties=['가상 사례이며 실제 대상·공지·사실 확인을 수행하지 않음']),
            text_sha256=hashlib.sha256(text.encode()).hexdigest()))

    text = '가상 시설 솔빛도서관의 안내문에는 “금요일 폐관 시각은 18시다”라고 적혀 있다.'
    quote = '금요일 폐관 시각은 18시다'
    for cid, scope, question, pair in (
            ('S01', 'text_internal', '안내문이 제시하는 금요일 폐관 시각은 18시인가?', 'S02'),
            ('S02', 'both', '안내문이 제시하는 시각은 무엇이며, 실제 이번 금요일에도 적용되는지 확인되었는가?', 'S01')):
        add(cid, 'scope_boundary', text, question, '안내문은 금요일 폐관 시각을 18시로 제시한다.',
            'supported', [quote], scope=scope, pair=pair, axis='question_scope')

    rule = '이 가상 규정에서 승인받은 팀만 금요일 사용 자격이 있다.'
    add('S03', 'necessary_condition', rule + ' 팀 가의 승인 여부는 제시하지 않는다.',
        '제시된 규정에 따라 팀 가에게 금요일 사용 자격이 있는가?',
        '팀 가에게 금요일 사용 자격이 있다.', 'unknown', pair='S04',
        assumptions=['승인은 필요 조건이며 이 문장만으로 충분 조건이라고 가정하지 않는다.'])
    denial = '팀 가는 승인받지 않았다.'
    add('S04', 'necessary_condition', rule + ' ' + denial,
        '제시된 규정에 따라 팀 가에게 금요일 사용 자격이 있는가?',
        '팀 가에게 금요일 사용 자격이 있다.', 'refuted', refute=[rule, denial], pair='S03',
        assumptions=['이 규정이 해당 팀과 시점에 적용되며 예외는 제시되지 않는다.'])

    positive = '대상 날짜인 금요일의 폐관 시각은 18시다.'
    negative = '대상 날짜인 금요일의 폐관 시각은 17시이며 18시가 아니다.'
    correction = '두 번째 기록은 첫 번째 기록을 정정하며, 첫 번째 기록의 시각을 대체한다.'
    add('S05', 'correction_vs_conflict', '첫 번째 기록: ' + positive + ' 두 번째 기록: ' + negative + ' ' + correction,
        '정정을 반영한 글에서 대상 날짜의 폐관 시각은 18시인가?',
        '정정을 반영한 대상 날짜의 폐관 시각은 18시다.', 'refuted',
        refute=[negative, correction], pair='S06', axis='correction_priority')
    add('S06', 'correction_vs_conflict', '기록 A: ' + positive + ' 기록 B: ' + negative +
        ' 두 기록은 같은 시설과 같은 날짜를 말하며 어느 기록이 우선하는지는 제시하지 않는다.',
        '두 기록을 함께 볼 때 대상 날짜의 폐관 시각이 18시라는 주장에 대한 근거 상태는?',
        '대상 날짜의 폐관 시각은 18시다.', 'conflict', support=[positive], refute=[negative],
        pair='S05', axis='correction_priority')

    approval = '팀 가는 금요일 사용 승인을 받았다.'
    use = '팀 가는 금요일에 실험실을 실제로 사용했다.'
    add('S07', 'approval_vs_action', approval,
        '글에서 팀 가의 금요일 실제 사용 사실이 확인되는가?',
        '팀 가는 금요일에 실험실을 실제로 사용했다.', 'unknown', pair='S08',
        assumptions=['승인 획득으로 실제 사용을 가정하지 않는다.'])
    add('S08', 'approval_vs_action', approval + ' ' + use,
        '글에서 팀 가의 금요일 실제 사용 사실이 확인되는가?',
        '팀 가는 금요일에 실험실을 실제로 사용했다.', 'supported', support=[use], pair='S07')
    return cases


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    text = json.dumps(cases, ensure_ascii=False, indent=2) + '\n'
    (OUTPUT / 'cases.json').write_text(text)
    manifest = dict(status='synthetic_development_not_independent_evaluation',
                    cases=8, families=4, semantic_review='assistant_draft_only',
                    new_training_runs=0, world_verification_performed=False,
                    cases_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('Wrote 8 synthetic development cases; no training, no independent review, no world check.')


if __name__ == '__main__':
    main()
