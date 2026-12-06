#!/usr/bin/env python3
"""Synthetic evaluator contracts, not a trained reasoner or independent test set."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/condition_update01'


def build_tasks():
    tasks = []

    def task(cid, records, specs, note):
        catalog = {}
        lines = []
        for rid, text in records:
            start = len('\n'.join(lines)) + (1 if lines else 0)
            catalog[rid] = dict(start=start, end=start + len(text), quote=text)
            lines.append(text)
        text = '\n'.join(lines)
        parts = [dict(part_id=pid, scope='text_internal', target_proposition=target,
                      expected=dict(scope='text_internal', status=status, value=value, evidence_ids=ids))
                 for pid, target, status, value, ids in specs]
        public = dict(case_id=cid, text=text,
                      question='각 대상 명제의 글 내부 근거 상태를 나누어 답하라.',
                      allowed_background=['제시된 규정은 명시된 대상과 시점에 적용된다.',
                                          '기재되지 않은 사실을 거짓으로 간주하지 않는다.',
                                          '명시되지 않은 충분 조건이나 역방향 함의를 추가하지 않는다.'],
                      evidence_catalog=catalog,
                      response_format=dict(required_parts=[{k: p[k] for k in ('part_id', 'scope', 'target_proposition')} for p in parts],
                                           fields=['part_id', 'scope', 'status', 'value', 'evidence_ids'],
                                           values='supported는 yes, refuted는 no, unknown은 null. 근거 ID는 기대값과 정확 비교하는 개발 초안.'))
        tasks.append(dict(case_id=cid, public_input=public, parts=parts, author_note=note,
                          review_status='pending_independent_review', evaluation_ready=False,
                          source_kind='assistant_synthetic_development',
                          exposure_history=['assistant가 사례와 정답 초안을 함께 작성; 독립 평가 금지'],
                          world_verification_performed=False,
                          text_sha256=hashlib.sha256(text.encode()).hexdigest()))

    approval = ('q2', '금요일 10시에 팀 가는 유효한 승인을 보유한다.')
    for cid, rule, status, value, ids in (
            ('N01', '금요일 10시에 사용 자격이 있는 팀은 반드시 그 시점의 유효한 승인을 보유한다.', 'unknown', None, []),
            ('N02', '금요일 10시에 유효한 승인을 보유한 모든 팀은 그 시점의 사용 자격이 있다.', 'supported', 'yes', ['q1', 'q2'])):
        task(cid, [('q1', rule), approval], [
            ('approval', '팀 가는 금요일 10시에 유효한 승인을 보유한다.', 'supported', 'yes', ['q2']),
            ('eligibility', '팀 가는 금요일 10시에 사용 자격이 있다.', status, value, ids),
            ('actual_use', '팀 가는 금요일 10시에 시설을 실제로 사용했다.', 'unknown', None, [])],
            '규정 방향만 바꾸는 짝. unknown은 해당 명제의 직접 지지/반박 인용이 없다는 채점 초안이며 논증은 연구 메모 참조.')

    records = [('r1', '이 가상 규정에서 각 시점의 사용 자격은 그 시점의 유효한 승인 보유와 필요충분 관계다.'),
               ('r2', '팀 가는 금요일 10시에 유효한 승인을 보유했다.'),
               ('r3', '팀 가는 금요일 11시에 유효한 승인을 보유한다.'),
               ('r4', '팀 나는 금요일 11시에 유효한 승인을 보유한다.')]
    for cid, updated in [('U01', False), ('U02', True)]:
        extra = [('r5', '팀 가의 승인은 금요일 10시 30분에 취소되어 11시에는 유효하지 않다. 이 기록은 팀 가의 11시 승인 상태에 한해서 r3을 정정하며, 10시 보유 이력과 팀 나의 기록은 정정하지 않는다.')] if updated else []
        task(cid, records + extra, [
            ('current_approval', '팀 가는 금요일 11시에 유효한 승인을 보유한다.', 'refuted' if updated else 'supported', 'no' if updated else 'yes', ['r5'] if updated else ['r3']),
            ('current_eligibility', '팀 가는 금요일 11시에 사용 자격이 있다.', 'refuted' if updated else 'supported', 'no' if updated else 'yes', ['r1', 'r5'] if updated else ['r1', 'r3']),
            ('historical_approval', '팀 가는 금요일 10시에 유효한 승인을 보유했다.', 'supported', 'yes', ['r2']),
            ('other_team_eligibility', '팀 나는 금요일 11시에 사용 자격이 있다.', 'supported', 'yes', ['r1', 'r4']),
            ('actual_use', '팀 가는 금요일 11시에 시설을 실제로 사용했다.', 'unknown', None, [])],
            '정정의 적용 범위를 명시했다. 현재 자격과 과거 보유 이력을 구분한다. 행위 발생은 승인이나 자격에서 도출하지 않는다.')
    return tasks


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    for item in tasks:
        for suffix, value in [('task', item), ('input', item['public_input'])]:
            (OUTPUT / f'{item["case_id"]}_{suffix}.json').write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    manifest = dict(status='synthetic_development_not_model_evaluation', tasks=len(tasks),
                    new_training_runs=0, model_calls=0,
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    file_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUTPUT.glob('*_*.json'))})
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('Prepared four synthetic tasks; no model evaluated or trained.')


if __name__ == '__main__':
    main()
