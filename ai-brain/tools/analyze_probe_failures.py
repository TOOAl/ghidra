#!/usr/bin/env python3
"""실패 로그 기반 규칙 개선을 위한 분석 스크립트.

다양한 한국어 문장 패턴을 MultiEventContextProbe에 입력하고,
어떤 단계에서 보류가 발생하는지 집계해 규칙 개선 우선순위를 제시한다.
실제 정확도 측정은 아니며, 연구용 휴리스틱 분석 도구다.
"""
import json
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.multi_event_context_probe import MultiEventContextProbe


def build_test_cases():
    """다양한 한국어 문장 패턴 (연구용 합성 예시, 실제 데이터 아님).

    각 항목: (원문, 질문, 라벨)
    """
    return [
        # 단순 문장
        ("가람가 도서관에서 독서 모임을 열었다.", "독서 모임을 연 사람은 누구인가?", "단순 행위자+장소+행동"),
        ("나래가 체육관에서 운동 수업을 열었다.", "운동 수업을 연 사람은 누구인가?", "단순 행위자+장소+행동"),
        # 다중 사건
        ("가람가 도서관에서 독서 모임을 열었다. 나래가 체육관에서 운동 수업을 열었다.", "운동 수업을 연 사람은 누구인가?", "다중 사건"),
        # 시간 표현
        ("회의는 2월 10일로 예정돼 있습니다.", "회의는 언제인가요?", "절대 날짜"),
        ("독서 모임은 오늘 열렸습니다.", "독서 모임은 언제인가요?", "상대 시간 오늘"),
        ("운동 수업은 내일 열립니다.", "운동 수업은 언제인가요?", "상대 시간 내일"),
        ("계획 회의는 어제 열렸습니다.", "계획 회의는 언제인가요?", "상대 시간 어제"),
        # 조건문
        ("비가 오면 모임을 취소합니다.", "모임은 언제 취소되나요?", "조건문"),
        ("계획이 변경되면 알려 주세요.", "계획이 변경되면 어떻게 하나요?", "조건문"),
        # 부정
        ("가람가 도서관에 오지 않았습니다.", "가람가 도서관에 왔나요?", "부정"),
        ("운동 수업을 취소하지 않았습니다.", "운동 수업을 취소했나요?", "부정"),
        # 모순 (같은 행위자, 다른 술어)
        ("가람가 도서관에서 독서 모임을 열었다. 가람가 체육관에서 운동 수업을 취소했다.", "가람가 무엇을 했는가?", "모순 후보"),
        # 상대 표현 + 기준 시간
        ("보고서는 모레 제출합니다.", "보고서는 언제 제출하나요?", "상대 시간 모레"),
        # 대칭 표현
        ("가람가 도서관에서 독서 모임을 열었다. 나래가 체육관에서 운동 수업을 열었다.", "그 모임에서 읽기를 한 사람은 누구인가?", "대칭 표현 질문"),
        # 원문에 없는 사건
        ("가람가 도서관에서 독서 모임을 열었다.", "수영 강습을 연 사람은 누구인가?", "수영 강습 질문 (원문 없음)"),
        # 짧은 문장
        ("운동이다.", "운동은 무엇인가?", "매우 짧은 문장"),
        # 구두점 없는 문장
        ("가람가 도서관에서 독서 모임을 열었다 나래가 체육관에서 운동 수업을 열었다", "운동 수업을 연 사람은 누구인가?", "구두점 없음"),
    ]


def analyze(probe, cases):
    results = []
    for text, question, label in cases:
        r = probe.probe(text, question)
        results.append({
            "label": label,
            "text": text[:60],
            "question": question[:40],
            "abstain": r.abstain,
            "failure_mode": r.failure_mode,
            "event_count": len(r.events),
            "relation_count": len(r.relations),
            "target_event": r.question_target.target_event_id,
            "target_confidence": r.question_target.confidence,
            "failure_log_count": len(r.failure_log),
            "failure_steps": [fl.step for fl in r.failure_log],
            "failure_severities": [fl.severity for fl in r.failure_log],
        })
    return results


def summarize(results):
    print("=== 실패 로그 분석 요약 (연구용, 정확도 측정 아님) ===\n")
    total = len(results)
    abstained = sum(1 for r in results if r["abstain"])
    print(f"총 테스트 케이스: {total}")
    print(f"보류 발생: {abstained} ({abstained/total*100:.1f}%)")
    print(f"정상 처리: {total - abstained} ({(total-abstained)/total*100:.1f}%)\n")

    failure_mode_counter = Counter(r["failure_mode"] for r in results if r["failure_mode"])
    print("보류 원인 (failure_mode):")
    for mode, count in failure_mode_counter.most_common():
        print(f"  {mode}: {count}건")

    step_counter = Counter()
    for r in results:
        for step in r["failure_steps"]:
            step_counter[step] += 1
    print("\n실패가 기록된 단계:")
    for step, count in step_counter.most_common():
        print(f"  {step}: {count}건")

    severity_counter = Counter()
    for r in results:
        for sev in r["failure_severities"]:
            severity_counter[sev] += 1
    print("\n심각도 분포:")
    for sev, count in severity_counter.most_common():
        print(f"  {sev}: {count}건")

    print("\n=== 개별 케이스 상세 ===")
    for r in results:
        status = "보류" if r["abstain"] else "정상"
        print(f"[{status}] {r['label']}: {r['text']}")
        print(f"  질문: {r['question']}")
        print(f"  failure_mode={r['failure_mode']}, events={r['event_count']}, "
              f"relations={r['relation_count']}, target={r['target_event']}, "
              f"conf={r['target_confidence']}, log_steps={r['failure_steps']}")


def main():
    probe = MultiEventContextProbe(seed=0)
    cases = build_test_cases()
    results = analyze(probe, cases)
    summarize(results)

    output = Path("state/language_understanding/probe_failure_analysis.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "origin": "research_heuristic_analysis_not_accuracy_measurement",
        "total_cases": len(results),
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n")
    print(f"\n결과 저장: {output}")


if __name__ == "__main__":
    main()
