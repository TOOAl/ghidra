# 가중치 갱신의 수학과 두 증거 축 첫 학습 비교

조사/실행일: 2026-11-08. 논문 조사, 실제 모델 업데이트, 구조의 수학적 해석을 구별해 기록한다.

## 1. 가중치 계산에서 구별해야 할 세 층

1. **표현/구조**: 입력의 사건·역할·내용을 무엇으로 표현하는가. 원문에서 관계를 잘못 구별하면 더 정교한 옵티마이저만으로 해석이 보장되지 않는다.
2. **목표/손실**: 어떤 예측 오류를 얼마나 벌주는가. 이번 비교에서 바꾸는 것은 주로 이 부분과 출력 분포의 제약이다.
3. **갱신 규칙**: 손실 미분을 실제 가중치 이동으로 어떻게 바꾸는가. Adam/SGD/자연기울기/목표별 투영은 여기서 서로 다른 선택이다.

이 셋을 동시에 바꾸면 무엇이 작용했는지 알기 어렵다. 이번 첫 실험은 문자 인코더와 Adam을 고정하고 출력 목표를 비교했다. 수학적 정합성은 의미 이해나 세계 진실의 보장이 아니다.

## 2. 가중치 갱신 문헌: 확인 범위와 적용 경계

### Adam — Kingma·Ba, arXiv:1412.6980

원문 https://arxiv.org/pdf/1412.6980 첫 청크의 초록·도입·Algorithm 1을 직접 확인했다. 전체 수렴 증명/실험을 재현한 것은 아니다.

수식은 좌표별로 다음과 같다.

- g_t = ∇L_t(θ)
- m_t = β1 m_(t-1) + (1-β1) g_t
- v_t = β2 v_(t-1) + (1-β2) g_t²
- m̂_t = m_t/(1-β1^t), v̂_t = v_t/(1-β2^t)
- θ_t = θ_(t-1) - α m̂_t/(√v̂_t + ε)

`brain_engine/gradient_updates.py::AdamUpdates.apply`는 이 모멘트/편향 보정/epsilon 위치를 사용한다. 모델 저장만으로는 재개가 동등하지 않아 m/v/step도 따로 보존한다. 새 목표 비교는 모두 새 Adam을 사용했다. 임의 좌표변환에서 Adam의 경로가 같다는 보장은 없고, raw gradient의 투영 제약이 Adam 이동 후에도 그대로 성립하는 것도 아니다.

### On the Convergence of Adam and Beyond — Reddi·Kale·Kumar, ICLR 2018

공식 초록/서지 확인: https://openreview.net/forum?id=ryQu7f-RZ . 토론 페이지의 일반 댓글은 근거로 채택하지 않았다. 초록은 Adam이 최적값으로 수렴하지 않는 단순 볼록 반례와 수정 방향을 제시한다. 본문 증명은 미독이다.

따라서 ‘널리 쓰는 Adam을 구현했으므로 무오류 성장/일반화가 보장된다’는 해석은 금지한다. AMSGrad 등과의 통제 비교는 후속 후보이며 이번에 구현하지 않았다. 볼록 반례가 곧 현재 실패의 원인이라는 뜻도 아니다.

### Decoupled Weight Decay Regularization — Loshchilov·Hutter, ICLR 2019

원문 초록/서지 확인: https://arxiv.org/abs/1711.05101 . Adam에서 L2 정규화와 decoupled weight decay가 동등하지 않다는 문제를 다룬다. 전체 알고리즘/실험 재현은 미수행.

현재 AdamUpdates에는 weight decay가 없다. 이번에도 추가하지 않았다. 차후 정규화 비교 시 ‘손실에 λ||θ||² 추가’와 ‘AdamW식 분리 감쇠’를 같은 방법이라고 부르지 않는다. 작은 학습자료 과적합에 참고할 후보지만 감쇠가 실제 관계 일반화를 해결한다는 보장은 없다. 감쇠계수·대상 파라미터·학습률과 탐색 예산을 고정해야 한다.

### Natural Gradient Works Efficiently in Learning — Amari, 1998

DOI 10.1162/089976698300017746. 서지/초록의 검색 반환만 확인했고 전문은 확보하지 않았다. 정보기하를 이용해 매개변수 공간의 구조를 고려하는 기울기를 다룬다.[1](https://www.semanticscholar.org/paper/Natural-Gradient-Works-Efficiently-in-Learning-Amari/5a767a341364de1f75bea85e0b12ba7d3586a461)

설명용 후보 식은 Δθ ≈ -α(F+λI)^(-1)g다. 이는 후속 연구에서 검토할 일반적인 감쇠 자연기울기 형태이지, 이번에 원전 전체에서 유도·검산한 구현식이 아니다. Fisher의 정의/추정/특이성/감쇠/계산비용을 먼저 정해야 한다. 제곱기울기 이동평균을 사용한다는 이유로 현재 Adam을 정확한 자연기울기라고 부를 수 없다. 미구현 후보로 보류한다.

### 기존 조사와 연결

PCGrad/다목적 학습 문헌은 `AUXILIARY_LEARNING_LITERATURE.md`, 논리·결합·대칭·집합 문헌은 `MATHEMATICAL_CORE_CANDIDATES.md`에 보존했다. 사고방식과 구조의 연구는 단일 알고리즘 선택이 아니라 ‘가정→수식→구현→반례→측정→수정’의 과정으로 진행한다. 논문을 지식으로 정리한 것과 모델 가중치가 이를 학습한 것은 다르다.

## 3. 실제 첫 실험: 세 조건

`evidence_axis_protocol.json`을 실행 전 작성했다. 기존 이름 쌍 분리의 학습2784/개발600행, 8구간 문자 인코더와 min/max 기록 집계를 유지했다. 시드7/11/19×세 조건=9개 실제 학습을 실행했다.

| 조건 | 출력 | 목적함수 |
|---|---|---|
| four_ce | 4 logits | 기존 4-state CE |
| four_plus_bits | 같은 4 logits | CE + 0.5 × (지지 marginal BCE + 반박 marginal BCE) |
| two_axes | 2 logits | 지지 BCE + 반박 BCE |

표적은 supported=(1,0), contradicted=(0,1), unknown=(0,0), conflict=(1,1)이다. 모델에 정답 비트나 구조화 관계를 입력하지 않고 동일한 문자열만 제공했다. 제공된 근거의 상태이지 세계의 진리나 논리 추론 완성을 뜻하지 않는다.

four_plus_bits는 네 상태 softmax의 주변확률로 두 축 손실을 계산한다. 두 축을 독립으로 강제하지 않는다. two_axes는 sigmoid값 s,r로 [s(1-r),(1-s)r,(1-s)(1-r),sr]를 구성하므로 조건부 독립 분포로 제한된다. 즉 P(supported)P(contradicted)=P(unknown)P(conflict)라는 제약이 생긴다. 이 등식은 네 상태 의미에 필수인 논리 법칙이 아니라 모델의 분포 가정이다.

모든 조건은 최종 네 상태 확률의 argmax로 결정했다. 임계값 탐색/단일기록 충돌 강제 마스킹/규칙 정답 합성은 없다. sum2 BCE는 factorized joint의 CE와 일치하지만 자유로운 4-way 분포보다 풍부한 표현이 아니다.

## 4. 통제와 남은 차이

- 모두 무작위 초기 인코더에서 시작, 완료 모델을 재사용하지 않음.
- 모든 출력 가중치/편향을0으로 시작해 초기 네 상태 확률이 정확히0.25로 같음. 같은 시드에서 공유 인코더도 같음. 이전 랜덤 출력층 실험과는 초기화가 다르므로 직접 향상폭 비교 금지.
- 각1500업데이트×배치64=96000목표, 상태별24000개. 새 Adam0.01, β1=.9/β2=.999/ε=1e-8 동일.
- 시드별 세 조건의 사례 인덱스열 완전 일치를 해시 검사. 중간 모델 선택/좋은 시드 선택 없음.
- four계열31364파라미터, two_axes31170개로194개 적음. 차이는 독립성 제약·헤드 용량·손실의 차이가 섞이므로 순수 ‘논리 분해 효과’로 해석 불가.
- four_plus_bits는 loss scale도 커진다. Adam의 적응적 정규화가 있으나 경로/epsilon/기울기 구성 차이를 없애 주지 않는다.
- 기존600행은 이미 관측한 개발 분할이다. 새 독립검증/수능학습이 아니다.

## 5. 결과: 3시드 개발 평균

| 지표 | four_ce | four_plus_bits | two_axes |
|---|---:|---:|---:|
| 학습정확도(모든 시드) |100%|100%|100%|
| 전체개발정확도 |91.94%|91.44%|84.50%|
| joint CE |0.173147|0.180586|0.536880|
| 두 주변확률 BCE 합 |0.248185|0.291491|0.536880|
| 단일근거→충돌 |13.33%|2.08%|24.17%|
| 원래충돌정확도 |100%|96.67%|95.00%|
| 한역할충돌정확도 |95.00%|93.33%|93.33%|
| 사건교환+한역할충돌 |94.17%|91.67%|92.50%|
| 정답이supported가아닌데supported로예측 |62/1320|124/1320|101/1320|

1320건은 같은600행 중 non-supported440행×3시드의 예측이다. 독립1320자료가 아니며 false support에는 contradicted/unknown/conflict→supported가 모두 포함된다. 단일근거 과잉충돌 분모는80행×3시드240예측이다.

four_plus_bits는 과잉충돌을 줄였지만 잘못된 지지는 두 배로 늘었고 전체성적도 낮다. two_axes는 현재 예산/구조에서는 전체 정확도와 확률 손실 모두 나빴다. 두 출력으로 논리적으로 나누면 더 잘 이해할 것이라는 가정을 이번 결과로 채택할 수 없다.

시드별 전체정확도는 four_ce 97.83/86.00/92.00%, four_plus_bits 91.00/96.00/87.33%, two_axes 87.50/83.17/82.83%다. 네 출력 비트손실 추가는 시드11에서 좋아져도 다른 두 시드에서는 악화했다. 평균만으로 안정된 우열이나 모든 두 축 접근의 불가능성을 주장하지 않는다.

## 6. 구현과 수치 검증

- `brain_engine/record_set_learner.py`: 기본 loss_delta 훅만 추출. 기존 loss/gradient 수식과 minmax/center_spread 기본 동작은 보존.
- `brain_engine/evidence_axis_learner.py`: 세 목적함수, stable logsumexp/logaddexp 기반 미분, 별도 evidence_axis_v1 체크포인트. 네 출력 주변확률 미분은 양/음 그룹 내부 softmax를 사용해 극단 logit에서도 0으로 나누지 않도록 함.
- `tools/run_evidence_axes.py`: 동일 표본/초기확률·예산/공통 joint CE·bit BCE·false support/조건별 지표.
- `tools/test_evidence_axes.py`: 표적 매핑·factorized 분포, 각 목표/모든 파라미터 종류의 수치미분, 초기확률·체크포인트, ±1000 logit의 유한 손실/미분4검사.
- `tools/test_adam_mathematics.py`: 원문 Algorithm1의 독립 수식 계산과3스텝 비교, 저장재개와연속실행동일성2검사.

위6개+기존기록별4+중심·차이3=13검사통과. py_compile/diff통과. CI등록/원격미실행. 테스트통과는 모델의 의미판단 정확성 보장이 아니다.

보존: `state/text_weight_pilot/evidence_axes01/`의9초기/9최종모델/9Adam/results.json, protocol·코드·원자료·모델해시와 실제노출/손실·기울기노름로그. 원자료 불변을 확인했다.

재현: 격리requirements-text-pilot.txt환경에서 OPENBLAS_NUM_THREADS=1 python tools/run_evidence_axes.py --output state/text_weight_pilot/evidence_axes02. 기존폴더거부. record_pair_split01/cases.json필요.

## 7. 다음 판단

수학적 구조는 가정과 실패를 명확히 했지만 이번 두 축 학습은 개선으로 채택하지 않는다. 특히 한 오류를 줄이고 false support를 늘린 결과를 환각방지 성과로 보고하지 않는다. 운영 코어 승격없음/수능학습0/일반환각방지미해결이다.

후속은 목표 변경을 고정한 상태에서 손실 스케일·옵티마이저/정규화 비교를 별도로 설계하거나, 기존 계획의 공유 기울기 투영을 수행할 수 있다. 새로운 조합 평가를 독립이라고 부르려면 선택/관측 이력부터 고정해야 한다. AdamW/AMSGrad/자연기울기/새역할결합 구현은 이번에 수행하지 않았다.
