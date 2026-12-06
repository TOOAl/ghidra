# 역할 병목 분리 비교: 경로·추론 snapshot·실행기 준비

## 이번에 완료한 것

사용자는 네 조건의 비교 경로와 학습 후 가중치를 남기는 준비를 요청했다. 이번에는 구현과 시험만 수행했다. 새로운 학습이나 optimizer 업데이트는 0회다. 첫 시험의 실패 결과와 원래 모델 소스는 변경하지 않았다.

추가 파일:

- `brain_engine/help_comparison_model.py`: 공유/역할별 head, 역할 전용/상태 결합 손실, 네 조건 factory, 고정 branch 질문 민감도.
- `brain_engine/help_inference_snapshot.py`: 추론 전용 가중치 저장·복원.
- `tools/run_help_role_comparison.py`: 명시적 실행 opt-in이 필요한 네 조건 실행기.
- 각 기능의 새 검사 세 파일.

## 비교 경로

| 조건 | 질문 | 역할 head | 학습 손실 |
|---|---|---|---|
| C0 | 원래 한국어 질문 | 공유 | 두 역할 + 상태 |
| C1 | 원래 한국어 질문 | 공유 | 두 역할만 |
| C2 | H/R 코드 | 공유 | 두 역할만 |
| C3 | 원래 한국어 질문 | 역할별 분리 | 두 역할만 |

동일 seed에서 모든 기존 매개변수는 같은 초기값이다. C3의 추가 recipient head도 기존 head를 똑같이 복사해서 시작하지만, 별도 배열로 만들어 학습 중 서로 덮어쓰지 않는다. 임시로 전역 params를 바꾸며 역할을 전환하지 않고 읽기용 경로 view를 사용한다. 역할별 gradient를 원래 매개변수 또는 별도 recipient 매개변수로 명시적으로 연결하고 encoder gradient를 합한다.

공유 모델은 62,534개, C3는 79,241개 매개변수다. C3의 encoder는 복제하지 않았다. 증가한 용량·외부 역할 routing은 성능 해석의 혼란변수로 그대로 공개한다. C2의 H/R도 자연어 이해가 아니라 역할 코드 대조다.

서술 상태를 학습하지 않는 C1~C3에서도 encoder가 바뀌어 상태 예측이 변할 수 있다. 그 점수를 상태 학습 성과로 비교하지 않는다. 이 조건들의 주 지표는 두 역할 동시 정답이다.

## 처음부터 신경 쓴 병목과 실수 방지

1. **질문 차이와 head 차이 혼동 방지**: question_sensitivity는 한 역할 branch를 고정하고 질문만 helper/recipient로 바꾼다. C3에서 helper branch와 recipient branch가 다른 것은 질문 효과의 증거가 아니다.
2. **부분 성공 과장 방지**: 두 역할 동시 정답, 개별 역할, 같은 구간 횟수, 상태와 전체 joint를 구분한다. 역할만 맞아도 상태가 틀리면 원래 전체 목표의 성공이 아니다.
3. **비교 초기화 오류 방지**: C0 계산·gradient가 원래 SingleHelpModel과 정확히 같은지 검사하고 네 조건의 공통 배열 초기값도 비교했다. 실제 실행 후에는 C0의 초기/최종 예측을 역사적 첫 실행과 대조한다. 불일치하면 비교 해석 가능 표지를 false로 둔다.
4. **학습량·자료 혼동 방지**: 기존 실행기의 같은 seed 배치 생성·고정 40 updates·batch 4 로직을 재사용한다. 입력은 원문이고 목표는 손실 계산에만 쓰며 개발군은 업데이트 batch에 넣지 않는다. 이번에 전체 실제 실행을 수행한 것은 아니다.
5. **유리한 결과 선택 방지**: 네 조건을 정해진 순서로 실행하고 고정 최종 step을 기록한다. 최고 개발 checkpoint를 골라내지 않는다. 중간 중단은 불완료로 남긴다.
6. **대상 구간 대신 NULL 학습 방지**: 역할 감독 누락은 거부한다. None을 부정 관계로 해석하지 않는다.
7. **설정 누락 복원 방지**: 역할 질문 문구, head routing, 차원, byte 한도, seed를 snapshot에 저장한다. 값만 복원하고 다른 질문으로 추론하는 오류를 피한다.
8. **자료·출처 혼동 방지**: 실행 결과에 자료/실행기/설계 소스 해시, snapshot에 모델 소스 해시와 조건·학습 step 출처를 기록한다. 해시는 독립성이나 신원 인증은 아니다.

이 장치들이 모든 AI 실수나 모든 성능 병목을 없애지는 않는다. 특히 같은 이름의 다른 사건, 현실 진위, 의미 모호성, 단일 seed 과적합은 해결하지 않았다.

## 학습 후 무엇을 남기는가

조건별 initial/final NPZ snapshot, 원문별 예측, 분모가 있는 역할/상태 집계, 업데이트와 노출 수, 손실 trace, 초기/최종 질문 민감도, 목표 역할 구간의 상대 log probability, 역할별 gradient cosine을 남긴다.

C3는 두 head의 매개변수 공간이 분리되어 있어 routed head gradient cosine이 0일 수 있다. 이는 설계상 경로 분리 결과이지 역할을 이해했다는 증거가 아니다. encoder cosine을 별도로 본다.

snapshot 저장 뒤 한 probe 입력의 예측과 질문 민감도가 정확히 복원되는지 실행 중 확인하고, 파일 해시를 결과에 남기도록 했다. 모든 입력의 semantic correctness를 검사하는 것은 아니다. timeout 등으로 업데이트 후 중단되면 가능할 경우 partial snapshot도 남긴다. 비유한 가중치나 저장장치 실패 시 partial 보존까지 보장하지 않는다.

**snapshot은 추론 전용**이다. Adam moments, 배치 cursor, 학습 재개 상태는 없으므로 이어 학습할 checkpoint라고 부르지 않는다. 같은 소스/NumPy를 요구하며 자동 migration을 하지 않는다.

기존 파일을 덮어쓰지 않고 같은 디렉터리의 임시 파일을 완성한 후 exclusive hard link로 공개한다. trusted local filesystem, 단일 writer를 가정한다. 디렉터리 fsync, 악성 NPZ 용량 제한, 전자서명·암호화·악의적 metadata 교체 방어는 제공하지 않는다. 해시와 provenance를 진실 인증으로 사용하지 않는다.

## 비용과 효율의 경계

분리한 것은 작은 역할 head이며 전체 encoder를 모델 두 개로 복제하지 않는다. 역할 view는 매개변수 배열을 복사하지 않고 참조한다. 안전성을 위해 각 gradient 배열은 독립적으로 만들며, 계산 graph/cache를 역할 간 공유하는 최적화는 아직 하지 않았다. 질문·가중치가 다른데 이전 cache를 재사용하면 틀릴 수 있으므로 먼저 정확성을 검사했다.

초기/최종의 민감도·gradient 진단은 추가 계산을 요구한다. 이것은 실제 실행 전체 시간 제한에 포함한다. 앞선 15초 학습 결과를 근거로 새 네 조건이 정확히 두 배 시간이 걸린다고 예측하지 않는다. 심각한 성능 병목은 실제 측정 후 최적화해야 하며, 복잡한 cache나 새 구조를 미리 늘리지 않는다.

## 실행 경계

기본 명령은 자료와 설정을 확인하고 시험 조건만 출력한다. 모델 학습·새 결과 디렉터리 생성은 하지 않는다.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python ai-brain/tools/run_help_role_comparison.py
```

다음 명령은 **별도 실행 결정 뒤에만** 사용한다. 이번에는 실행하지 않았다.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python ai-brain/tools/run_help_role_comparison.py \
  --execute-comparison \
  --output ai-brain/state/language_understanding/help_role_comparison_run01
```

제안 범위는 기존 자료 재사용, seed 7, 네 조건 × 40 updates, batch 4, 총 최대 160 updates/640 학습 원문 노출/600초 협력적 제한이다. 원래 승인된 첫 80 updates와 별개다. 이미 존재하는 출력 디렉터리는 거부한다. 중간 결과를 계속 저장하며 단일 계산 중 즉시 종료하는 하드 실시간 제한은 아니다. 계획 JSON은 설계 당시 미구현 상태를 보존하고 현재 구현 상태는 이 문서·소스·검사를 따른다.

## 검증 결과

새 비교 경로 7 + snapshot 4 + 실행기 연결 3 + 기존 모델 7 + 이전 진단 5 + 해석 연결 7 + 근거 검증기 7 = 로컬 40개 통과.

- 분리 head의 역할 전용/결합 손실을 tiny 모델에서 유한차분 검산: epsilon 1e-5, 절대 허용오차 2e-8.
- 모든 비임베딩 좌표 및 사용된 임베딩 좌표 검사.
- 공유 경로의 기존 loss/gradient와 정확 일치.
- 분리 배열의 비공유와 역할별 head gradient 경로 확인.
- tiny fixture snapshot의 두 routing round-trip에서 가중치·질문·예측·민감도 정확 일치.
- NumPy/소스 변경, inventory/shape/dtype/비유한 배열, 덮어쓰기 거부.
- 실행 opt-in 없이 학습하지 않는 기본 CLI 및 상태 점수가 역할 pair 지표를 오염하지 않는지 확인.

snapshot fixture의 알려진 수치 변경과 유한차분 임시 perturbation만 사용했고 optimizer 적용은 0회다. 학습된 가중치가 저장됐다는 주장이 아니라 **향후 그것을 남길 코드와 검사가 준비됐다**는 결과다. py_compile와 git diff --check 통과. 전체 저장소 회귀·원격 CI 및 네 조건 실제 실행은 미실행.

기록: `state/language_understanding/help_comparison_preparation01/TESTS.txt`, verification.json.
