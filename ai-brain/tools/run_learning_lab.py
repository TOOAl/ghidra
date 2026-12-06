#!/usr/bin/env python3
"""Run isolated synthetic learning pilots; never modify production brain state."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import sys

BRAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BRAIN))
from brain_engine.learning_lab import experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=BRAIN / 'research/pilot_protocol.json')
    parser.add_argument('--output-dir', type=Path, default=BRAIN / 'state/learning_lab')
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text(encoding='utf-8'))
    report = experiment(config)
    report.update(measured_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  implementation_sha256=hashlib.sha256((BRAIN / 'brain_engine/learning_lab.py').read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'results.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# 작은 학습 모델 — 통제 실험 결과', '',
             '프로그램으로 생성한 숫자 과제입니다. 논문 재현·자연어 이해·뇌 동등성 검증이 아닙니다.',
             '배포 모델은 변경하지 않았습니다. 논문 본문·환자 자료·외부 모델 출력·금고 파일럿 정답은 교재로 사용하지 않았습니다.',
             '', f"고정 seed {config['seeds']}; 은닉 뉴런 {config['hidden_units']}; 학습률 {config['learning_rate']}",
             f"원래 프로토콜 digest: `{report['protocol_digest']}`", '',
             '## E1 — 순차 학습과 재생', '',
             '| 조건 | 마지막 전체 정확도 평균 | 신규 과제 직후 정확도 평균 | 망각 평균 | 정확도 최저 seed |',
             '|---|---:|---:|---:|---:|']
    for condition, values in report['replay_summary'].items():
        lines.append(f"| {condition} | {values['final_mean_accuracy']['mean']:.1%} | "
                     f"{values['new_task_accuracy']['mean']:.1%} | {values['forgetting']['mean']:.1%} | "
                     f"{values['final_mean_accuracy']['min']:.1%} |")
    lines += ['', '망각은 이전 과제의 관측 최고 성능에서 마지막 성능이 하락한 양입니다.',
              '조건별 총 가중치 갱신 횟수는 같지만 replay는 새 사례 일부를 대체합니다.',
              'hard_replay의 선택 점수 계산은 추가 forward 비용을 쓰며 FLOPs가 같다고 주장하지 않습니다.',
              'buffer는 32개지만 선택 과정은 이전 합성 학습 사례를 재구성해 사용합니다. 전체 메모리 32개 제한의 스트리밍 실험이 아닙니다.',
              '', '## E2 — 제공된 맥락 특징의 효과', '',
              '| 조건 | 정확도 평균 | 클래스 균형 정확도 평균 | 잘못된 모순 판정 비율 평균 |',
              '|---|---:|---:|---:|']
    for condition, values in report['context_summary'].items():
        lines.append(f"| {condition} | {values['accuracy']['mean']:.1%} | "
                     f"{values['macro_class_accuracy']['mean']:.1%} | {values['false_contradiction_rate']['mean']:.1%} |")
    lines += ['', '맥락 존재·일치와 값 일치 특징은 프로그램이 제공했습니다. 모델이 문장을 읽어 알아낸 것이 아닙니다.',
              '학습/평가 entity ID는 분리했지만 같은 특징 조합과 규칙을 사용합니다. 새로운 의미 규칙이나 언어로의 일반화 증거가 아닙니다.',
              '', '## 결정', '',
              '관측 결과는 이 숫자 과제의 진단 자료입니다. 양성 결과도 배포 승인으로 쓰지 않습니다.',
              '다음 단계는 효과의 재현·추가 과제·사람이 검토한 자연어 평가이며, 실패/퇴화도 함께 보존합니다.',
              '전체 seed별 점수·혼동표·가중치·갱신 수·forward 수·시간: `results.json`.']
    summary = args.output_dir / 'summary.md'
    summary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('\nReport:', summary)


if __name__ == '__main__':
    main()
