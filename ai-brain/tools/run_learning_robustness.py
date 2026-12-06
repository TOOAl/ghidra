#!/usr/bin/env python3
"""All specified task families/orders/seeds, with paired failure reporting."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import digest, run_replay


def paired_cells(runs, protocol):
    cells = []
    for family in protocol['families']:
        for order in protocol['orders']:
            group = [r for r in runs if r['family'] == family and r['order'] == order]
            baseline = {r['seed']: r for r in group if r['condition'] == 'sequential'}
            for condition in ('uniform_replay', 'hard_replay'):
                deltas, new_deltas, forgetting_deltas = [], [], []
                for seed in protocol['seeds']:
                    arm = next(r for r in group if r['seed'] == seed and r['condition'] == condition)
                    base = baseline[seed]
                    deltas.append(arm['final_mean_accuracy'] - base['final_mean_accuracy'])
                    new_deltas.append(arm['new_task_accuracy'] - base['new_task_accuracy'])
                    forgetting_deltas.append(arm['forgetting'] - base['forgetting'])
                gain, new = statistics.mean(deltas), statistics.mean(new_deltas)
                cells.append({'family': family, 'order': order, 'condition': condition,
                              'final_gain': gain, 'new_task_delta': new,
                              'forgetting_delta': statistics.mean(forgetting_deltas),
                              'seed_final_deltas': deltas, 'seed_new_task_deltas': new_deltas,
                              'seed_regressions': sum(d < 0 for d in deltas),
                              'passes': gain > protocol['comparisons']['accuracy_gain_required'] and
                              new >= -protocol['comparisons']['max_new_task_accuracy_drop']})
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'research/robustness_protocol.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'state/learning_lab/robustness')
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    runs, failures = [], []
    for family in protocol['families']:
        for order in protocol['orders']:
            config = copy.deepcopy(protocol)
            config['replay'].update(task_family=family, task_order=order)
            for seed in protocol['seeds']:
                for condition in protocol['replay']['conditions']:
                    try:
                        result = run_replay(config, seed, condition)
                        result.update(family=family, order=order)
                        runs.append(result)
                    except Exception as exc:
                        failures.append({'family': family, 'order': order, 'seed': seed,
                                         'condition': condition, 'error': repr(exc)})
    # Incomplete comparisons are not scored as successes.
    cells = paired_cells(runs, protocol) if not failures else []
    report = {'protocol_digest': digest(protocol), 'measured_at': datetime.now(timezone.utc).isoformat(),
              'implementation_sha256': hashlib.sha256((ROOT / 'brain_engine/learning_lab.py').read_bytes()).hexdigest(),
              'runs': runs, 'failures': failures, 'paired_cells': cells, 'production_promoted': False}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# 과제·순서 변경 검증 결과', '',
             f"프로토콜 digest: `{report['protocol_digest']}`", '',
             f'완료 {len(runs)}개 실행, 실행 예외 {len(failures)}개. 3 과제군 × 6 순서 × 5 seed × 3 조건.',
             '기존 seed를 재사용한 탐색적 후속 실험이며 독립 블라인드 검증이 아니다.', '',
             '판정: 순차 학습 대비 최종 정확도 평균이 상승하고, 신규 과제 정확도 하락이 5%p 이내여야 통과.',
             '통과는 이 수치 기준에 한정된다. 모든 조합 통과만으로 언어 이해나 배포 적합성을 주장하지 않는다.', '',
             '| 과제군 | 순서 | 재생 | 최종 정확도 변화(%p) | 신규 과제 변화(%p) | seed별 최종 퇴화 수 | 기준 통과 |',
             '|---|---|---|---:|---:|---:|---|']
    for c in cells:
        lines.append(f"| {c['family']} | {''.join(map(str,c['order']))} | {c['condition']} | "
                     f"{100*c['final_gain']:+.2f} | {100*c['new_task_delta']:+.2f} | "
                     f"{c['seed_regressions']}/5 | {'예' if c['passes'] else '아니오'} |")
    lines += ['', '## 요약과 조치', '']
    for condition in ('uniform_replay', 'hard_replay'):
        arm = [c for c in cells if c['condition'] == condition]
        lines.append(f"- {condition}: {sum(c['passes'] for c in arm)}/{len(arm)} 조합 통과, "
                     f"개별 seed 최종 퇴화 {sum(c['seed_regressions'] for c in arm)}/{5*len(arm)}건.")
    lines += ['- 보편적 개선은 실패 조합이 하나라도 있으면 보류한다. 결과를 보고 학습률·예산을 고쳐 같은 평가로 재승인하지 않는다.',
              '- 실패 교정은 우선 주장 축소와 배포 차단이다. 알고리즘 수정은 별도 개발 자료와 새 고정 평가로 검증해야 한다.',
              '- 동일 업데이트 수이며 hard replay의 선택용 forward 비용은 추가된다. 전체 원시 결과에 비용과 가중치를 보존했다.',
              '- 과거 사례 전체를 재방문하는 offline 선택이다. 총 메모리 32개 제한이나 실제 언어 일반화는 검증하지 않았다.',
              '- 자연어 평가 문항은 별도 사람 검토 대기 상태다. 이 신경망에 문장을 넣어 평가한 결과가 아니다.']
    summary = '\n'.join(lines) + '\n'
    (args.output_dir / 'summary.md').write_text(summary)
    print(summary)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
