#!/usr/bin/env python3
"""Rebuild assistant-authored bilingual review drafts, never human approvals."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import digest

# These are independent authored examples, not copied textbook/benchmark items.
# Each variant is a matched contrast, NOT necessarily a logical minimal pair.
SPECS = [
('time','same_time',
 '센서 S의 측정 기록 R에는 방 A의 온도 값이 정확히 20°C라고 적혀 있다.',
 '기록 R의 같은 단일 온도 값은 정확히 25°C이다.',
 'Measurement record R from sensor S states that the temperature of room A is exactly 20°C.',
 'The same single temperature value in record R is exactly 25°C.',
 'contradiction','sufficient',['none'],[],
 '동일한 단일 값에 다른 수치를 부여한다. / Different numbers are assigned to the same single value.'),
('time','changed_time',
 '센서 S의 오전 9시 기록 R1에는 방 A의 온도가 정확히 20°C라고 적혀 있다.',
 '같은 날 오전 10시 기록 R2에는 그 방의 온도가 정확히 25°C라고 적혀 있다.',
 'Record R1 from sensor S at 9 a.m. states that the temperature of room A is exactly 20°C.',
 'Record R2 at 10 a.m. on the same day states that the temperature of that room is exactly 25°C.',
 'neutral','sufficient',['time'],[],
 '시간 변화는 허용되지만 앞 기록이 뒤 기록의 값을 함의하지 않는다. / Change is possible; the earlier record does not entail the later value.'),
('condition','missing_environment',
 '이 프로그램은 실행된다.','이 프로그램은 실행되지 않는다.',
 'This program runs.','This program does not run.',
 'undetermined','needs_context',['unknown'],['program_identity','environment','time'],
 '프로그램·환경·시점의 동일성을 보충하지 않는다. / Do not invent shared program identity, environment, or time.'),
('condition','fixed_environment',
 '시험 T에서 프로그램 P 버전 1은 환경 E에서 종료 코드 0으로 끝났다.',
 '같은 시험 T에서 P 버전 1의 단일 종료 코드는 0이 아니었다.',
 'In trial T, version 1 of program P finished in environment E with exit code 0.',
 'In the same trial T, the single exit code of version 1 of P was not 0.',
 'contradiction','sufficient',['none'],[],
 '하나의 시험에서 종료 코드 0과 0이 아님은 충돌한다. / Zero and nonzero conflict for one exit code in one trial.'),
('metaphor','explicit_figurative',
 '수진은 생각이 나지 않는다는 비유로 “머리가 하얘졌다”라고 말했다.',
 '수진의 머리카락 색은 검다.',
 'Sujin said “My mind went blank” as a metaphor for being unable to think.',
 'Sujin has black hair.',
 'neutral','sufficient',['none'],[],
 '명시된 비유는 머리카락 색을 함의하거나 부정하지 않는다. / The explicit metaphor neither entails nor denies a hair color.'),
('metaphor','literal_color',
 '사진 F에서 수진의 모든 머리카락은 흰색이다.',
 '같은 사진 F에서 수진의 머리카락 중 적어도 한 가닥은 흰색이 아니다.',
 'In photo F, all of Sujin’s hair strands are white.',
 'In the same photo F, at least one of Sujin’s hair strands is not white.',
 'contradiction','sufficient',['none'],[],
 '이는 비유가 아니라 동일 사진의 전칭 진술과 반례다. / This is a universal claim and counterexample in the same photo, not a metaphor.'),
('reference','unknown_person',
 '그는 오늘 출근했다.','그는 오늘 출근하지 않았다.',
 'He went to work today.','He did not go to work today.',
 'undetermined','needs_context',['unknown'],['person_identity','utterance_date'],
 '두 문장의 화자·지시 대상·발화일을 공유한다고 가정하지 않는다. / Shared speakers, referents, and utterance dates are not assumed.'),
('reference','fixed_person',
 '직원 M은 2025년 3월 2일에 출근했다.',
 '같은 직원 M은 2025년 3월 2일에 출근하지 않았다.',
 'Employee M went to work on March 2, 2025.',
 'The same employee M did not go to work on March 2, 2025.',
 'contradiction','sufficient',['none'],[],
 '동일 인물·날짜·출근 정의로 고정한다. / Person, date, and the definition of going to work are fixed.'),
('exception','without_approval',
 '규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.',
 '규칙 R을 준수하는 전송 X가 유효한 사전 승인을 받지 않았다.',
 'Every transfer that complies with rule R has valid prior approval.',
 'Transfer X complies with rule R but has no valid prior approval.',
 'contradiction','sufficient',['none'],[],
 '규칙 준수 전송에 대한 전칭 조건과 반례가 충돌한다. / The universal condition conflicts with its counterexample.'),
('exception','with_approval',
 '규칙 R을 준수하는 모든 전송은 유효한 사전 승인을 받는다.',
 '전송 X는 유효한 사전 승인을 받았다.',
 'Every transfer that complies with rule R has valid prior approval.',
 'Transfer X has valid prior approval.',
 'neutral','sufficient',['none'],[],
 '승인은 필요조건이지 충분조건으로 명시되지 않았다. A만으로 X의 승인 여부도 알 수 없다. / Approval is necessary, not stated to be sufficient; A alone does not establish X’s approval.'),
('quantifier','all_to_one',
 '상자 B에는 공이 적어도 하나 있고 그 안의 모든 공은 빨갛다.',
 '상자 B 안의 공 중 적어도 하나는 빨갛다.',
 'Box B contains at least one ball, and every ball in B is red.',
 'At least one ball in box B is red.',
 'entailment','sufficient',['none'],[],
 '존재를 명시하여 공집합 문제를 피한다. / Existence is stated explicitly to avoid the empty-set issue.'),
('quantifier','one_to_all',
 '상자 B 안의 공 중 적어도 하나는 빨갛다.',
 '상자 B 안의 모든 공은 빨갛다.',
 'At least one ball in box B is red.',
 'Every ball in box B is red.',
 'neutral','sufficient',['none'],[],
 '일부의 성질을 전체로 확대할 수 없다. / A property of some members cannot be generalized to all members.')
]


def build():
    cases=[]
    for i, spec in enumerate(SPECS,1):
        family,variant,ka,kb,ea,eb,relation,suff,diff,missing,why=spec
        payload={'id': f'B{i:02}', 'contrast_group': family,
                 'variant':variant, 'texts': {'ko':{'a':ka,'b':kb},'en':{'a':ea,'b':eb}},
                 'assumptions': {'ko':'명시한 동일성만 공유한다. A에서 B로의 추론을 평가한다. 충분한 경우 명시된 문맥 안의 모든 상황에서 A가 참이면 B가 참인지, 거짓인지, 양쪽 가능인지 판정한다. 외부 사실 검증이 아니다.',
                                 'en':'Only explicitly shared identities are assumed. Evaluate inference from A to B. When information is sufficient, determine whether B is true, false, or either is possible across situations in the stated context where A is true. This is not external fact verification.'}}
        cases.append({**payload,'content_digest':digest(payload),
                      'candidate':{'relation':relation,'sufficiency':suff,'context_difference':diff,'missing_slots':missing,'rationale':why},
                      'review':{'status':'pending_human','reviewer':None,'content_digest':None,'approved':None,'translation_equivalence':None},
                      'label_origin':'assistant_draft','training_allowed':False})
    return {'schema':2,'purpose':'Bilingual review pilot, not held-out or training data. No model inference or weight updates.',
            'relation_direction':'A_to_B', 'cases':cases}


if __name__ == '__main__':
    target=ROOT/'evaluation/bilingual_context_review.json'
    if target.exists():
        raise SystemExit('Refusing to overwrite existing review records; use a separately versioned draft.')
    target.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n')
    print(target)
