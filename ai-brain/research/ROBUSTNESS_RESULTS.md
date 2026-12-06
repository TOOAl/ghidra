# 과제·순서 변경 검증 결과

프로토콜 digest: `359330b78a8f17b8e8d206d1c3c3897cec13681b7ebcdeebd31e3b8ce14beb27`

완료 270개 실행, 실행 예외 0개. 3 과제군 × 6 순서 × 5 seed × 3 조건.
기존 seed를 재사용한 탐색적 후속 실험이며 독립 블라인드 검증이 아니다.

판정: 순차 학습 대비 최종 정확도 평균이 상승하고, 신규 과제 정확도 하락이 5%p 이내여야 통과.
통과는 이 수치 기준에 한정된다. 모든 조합 통과만으로 언어 이해나 배포 적합성을 주장하지 않는다.

| 과제군 | 순서 | 재생 | 최종 정확도 변화(%p) | 신규 과제 변화(%p) | seed별 최종 퇴화 수 | 기준 통과 |
|---|---|---|---:|---:|---:|---|
| axis | 012 | uniform_replay | +35.68 | -3.70 | 0/5 | 예 |
| axis | 012 | hard_replay | +20.42 | -3.39 | 0/5 | 예 |
| axis | 021 | uniform_replay | +22.14 | -2.66 | 0/5 | 예 |
| axis | 021 | hard_replay | +17.66 | -1.15 | 0/5 | 예 |
| axis | 102 | uniform_replay | +35.47 | -3.75 | 0/5 | 예 |
| axis | 102 | hard_replay | +28.75 | -1.61 | 0/5 | 예 |
| axis | 120 | uniform_replay | +34.17 | -6.82 | 0/5 | 아니오 |
| axis | 120 | hard_replay | +16.77 | -5.89 | 0/5 | 아니오 |
| axis | 201 | uniform_replay | +20.78 | -2.40 | 0/5 | 예 |
| axis | 201 | hard_replay | +14.84 | -2.92 | 0/5 | 예 |
| axis | 210 | uniform_replay | +33.39 | -3.80 | 0/5 | 예 |
| axis | 210 | hard_replay | +19.48 | -3.12 | 0/5 | 예 |
| diagonal | 012 | uniform_replay | +33.80 | -5.57 | 0/5 | 아니오 |
| diagonal | 012 | hard_replay | +20.16 | -4.74 | 0/5 | 예 |
| diagonal | 021 | uniform_replay | +19.38 | -5.62 | 0/5 | 아니오 |
| diagonal | 021 | hard_replay | +12.66 | -4.64 | 0/5 | 예 |
| diagonal | 102 | uniform_replay | +30.31 | -5.00 | 0/5 | 예 |
| diagonal | 102 | hard_replay | +20.47 | -2.76 | 0/5 | 예 |
| diagonal | 120 | uniform_replay | +31.61 | -3.28 | 0/5 | 예 |
| diagonal | 120 | hard_replay | +16.56 | -3.28 | 0/5 | 예 |
| diagonal | 201 | uniform_replay | +17.14 | -4.90 | 0/5 | 예 |
| diagonal | 201 | hard_replay | +16.46 | -4.27 | 0/5 | 예 |
| diagonal | 210 | uniform_replay | +28.80 | -4.58 | 0/5 | 예 |
| diagonal | 210 | hard_replay | +13.91 | -6.09 | 0/5 | 아니오 |
| nonlinear | 012 | uniform_replay | +16.93 | +2.24 | 0/5 | 예 |
| nonlinear | 012 | hard_replay | +2.97 | -0.47 | 2/5 | 예 |
| nonlinear | 021 | uniform_replay | +15.31 | -0.47 | 1/5 | 예 |
| nonlinear | 021 | hard_replay | +2.60 | -5.42 | 2/5 | 아니오 |
| nonlinear | 102 | uniform_replay | +2.71 | -6.46 | 0/5 | 아니오 |
| nonlinear | 102 | hard_replay | +1.61 | -0.78 | 1/5 | 예 |
| nonlinear | 120 | uniform_replay | +9.06 | -5.47 | 0/5 | 아니오 |
| nonlinear | 120 | hard_replay | +2.86 | -3.39 | 2/5 | 예 |
| nonlinear | 201 | uniform_replay | +10.62 | -5.57 | 0/5 | 아니오 |
| nonlinear | 201 | hard_replay | -0.26 | -3.07 | 3/5 | 아니오 |
| nonlinear | 210 | uniform_replay | +13.70 | -3.33 | 1/5 | 예 |
| nonlinear | 210 | hard_replay | +3.65 | -0.99 | 0/5 | 예 |

## 요약과 조치

- uniform_replay: 12/18 조합 통과, 개별 seed 최종 퇴화 2/90건.
- hard_replay: 14/18 조합 통과, 개별 seed 최종 퇴화 10/90건.
- 보편적 개선은 실패 조합이 하나라도 있으면 보류한다. 결과를 보고 학습률·예산을 고쳐 같은 평가로 재승인하지 않는다.
- 실패 교정은 우선 주장 축소와 배포 차단이다. 알고리즘 수정은 별도 개발 자료와 새 고정 평가로 검증해야 한다.
- 동일 업데이트 수이며 hard replay의 선택용 forward 비용은 추가된다. 전체 원시 결과에 비용과 가중치를 보존했다.
- 과거 사례 전체를 재방문하는 offline 선택이다. 총 메모리 32개 제한이나 실제 언어 일반화는 검증하지 않았다.
- 자연어 평가 문항은 별도 사람 검토 대기 상태다. 이 신경망에 문장을 넣어 평가한 결과가 아니다.
