# H1a 구간 예측기: 첫 구현과 수치 검증

## 상태

`brain_engine/h1a_span.py`에 NumPy 기반 byte 양방향 GRU와 질문 조건부 구간/NULL 예측기를 구현했다. **무작위 초기 상태의 연구용 모델**이며 운영 코어에 연결하지 않았다. 의미 학습·전이 평가·독립 의미 검토를 하지 않았다. optimizer 적용0, 새 학습0이다.

직전 H1a 설계의 계산을 실행 가능한 함수로 옮긴 단계다. 모델을 만들었다는 사실과 이해를 학습했다는 결과를 구별한다.

## 1. 구현 내용

- byte256 embedding32.
- 질문/본문에 파라미터를 공유하는 양방향 GRU, 방향별 hidden64.
- 각 본문 경계의 앞/뒤 상태128차원과 질문 요약128차원을 연결.
- tanh64 MLP에서 시작/끝 점수2개.
- 질문 요약에서 NULL 점수1개.
- 유효한 시작<끝 구간과 NULL 전체에 대한 공동 softmax.
- 한 정답 구간 또는 NULL에 대한 cross-entropy와 수동 역전파.

학습 파라미터는 설계와 같은 **62,147개**다. 수치 검산을 우선해 현재 float64로 구현했으며 파라미터 배열 합계는 **497,176bytes**다. 직전 문서의248,588bytes는 float32를 가정한 산술값이었다. 활성값·gradient·optimizer·Python 메모리를 포함한 총 사용량은 둘 다 아니다.

`forward(text, question)`는 구간/NULL log probability와 계산 cache를 반환한다. `predict`는 구간 문자 offset과 원문 인용 또는 NULL을 반환한다. `loss_grad`는 손실과 gradient를 반환할 뿐 파라미터를 갱신하지 않는다. 추론에 정답 역할명·구문 트리·해석 후보를 받지 않는다.

## 2. 문자와 byte 경계

UTF-8 byte로 인코딩하지만 출력 구간은 Python Unicode code-point offset이다. 입력의 원문 문자 경계만 후보로 만들어 한국어/이모지를 byte 중간에서 자르지 않는다. 공백 제거·Unicode 정규화·의미 역할 규칙을 넣지 않았다.

- ‘가a🙂’의 byte 경계:0,3,4,8.
- 문자3개에 대한 유효 비어 있지 않은 구간6개와 NULL1개.
- 결합 문자 ‘e+악센트’는 code point2개다. 시각적 한 글자(grapheme cluster) 경계까지 보장하지 않는다.
- 본문 기본 제한256bytes, 질문128bytes. 초과 입력을 조용히 자르지 않고 오류로 드러낸다. 이는 현재 연구 구현의 안전 한도이지 궁극 두뇌의 한계가 아니다.
- 빈 본문은 NULL만 가능하다. 빈 질문은 거부한다.

현재 본문 하나에 대한 API이며 H1 계약의 allowed_context를 별도 출처별 구간으로 결합하는 어댑터는 없다. 다중 지문·불연속 근거·복수 해석 생성도 미구현이다.

## 3. 역전파 검산

검사용으로 embedding2/방향별 hidden2/head3인 작은 모델을 사용했다. 짧은 한국어/영문 본문과 한국어 질문에서 정답이 span인 경우와 NULL인 경우를 각각 검사했다.

유한차분 대상:
- 모든 비-embedding 파라미터 원소.
- 본문/질문에서 실제 사용한 byte의 모든 embedding 원소.
- 사용하지 않은 embedding 행의 gradient는0인지 확인.

본문·질문과 양방향에서 공유되는 파라미터의 gradient 합산도 이 계산에 포함한다. 중심차분 epsilon=1e-5, 비교 atol=2e-8/rtol=2e-4다. 검산 때 바꾼 값을 복구하고 전체 파라미터가 초기값과 정확히 같은지 검사했다. 최적화 단계나 문항 학습으로 세지 않는다.

이 작은 유한차분 통과가 모든 길이·정밀도·수치 영역의 무오류 보장은 아니다. 비유한 점수/gradient는 오류를 발생시킨다.

## 4. 실제 검사와 보존 파일

- `tools/test_h1a_span.py`: 새 unittest10개.
- `tools/test_h1_io_contract.py`: 기존 경계 검사8개.
- `state/language_understanding/h1a_implementation01/TESTS.txt`:18개 로컬 실행 로그.
- 같은 폴더 `verification.json`: 파라미터 수/정밀도/검사 조건/소스 SHA256/실행 관측값.

실행:

```
OPENBLAS_NUM_THREADS=1 .venv/bin/python ai-brain/tools/test_h1a_span.py -v
.venv/bin/python ai-brain/tools/test_h1_io_contract.py -v
```

기록한 실행에서 **18개 검사 통과**, 두 새 파일 py_compile과 git diff --check 통과. workflow의 기존 NumPy 검사 단계에 두 검사를 등록했다. 원격 CI는 실행하지 않았다.

검사 항목: 문자 경계, 구간 공간/정규화, 빈 본문, 잘못된 offset, byte 초과, seed 재현, 질문 변경에 대한 출력 변화, 이전 hash 특징에서 같았던 합성 문자열의 구별, gradient, 순전파/역전파 후 파라미터 불변.

질문·문자 순서에 출력이 달라진다는 것은 **올바르게 이해했다는 뜻이 아니다**. 학습되지 않은 무작위 신경망도 그런 민감성을 보일 수 있다.

## 5. 작은 실행 관측

기본 모델에서 의미 없는 반복 문자32개(96bytes), 질문7bytes, 임의 구간 target으로 순전파+역전파를5회 호출했다. 손실과 gradient는 유한했고 파라미터는 변하지 않았다. 로컬 관측은 회당 약0.016–0.021초였으며 각 값을 JSON에 저장했다.

이는 warmup을 분리한 성능 벤치마크도 아니고 실제 데이터 학습 속도나 peak RAM 측정도 아니다. 기본 제한 전체·다양한 길이·배치·장시간 학습의 속도를 보장하지 않는다. 임의 구간은 수치 실행을 위한 fixture일 뿐 의미 정답이 아니다.

## 6. 아직 빠진 것과 다음 단계

- 실제 자료/독립 의미 검토/권리·노출 분할.
- 학습 실행기, optimizer 연결, 모델+optimizer 저장/재개 계약.
- 질문별 대상 관계의 학습과 새 문형/질문의 전이 평가.
- NULL의 과잉 선택과 강제 span 선택의 균형·보정.
- 전체 H1의 가변 해석 목록과 근거 연결 출력.

공동 softmax는 구간 수의 영향을 받으며 log probability는 검증된 신뢰도나 현실 참의 확률이 아니다. 출력이 NULL이라고 실제 사실이 거짓이라는 의미도 아니다.

다음 코드 검증은 저장/재개와 optimizer를 연결할 때 기존 상태를 잃지 않는지 확인하는 것이다. 그 뒤라도 의미 자료·분할·채택 기준이 해결되기 전에는 본 학습을 자동 시작하지 않는다. 지금 확인한 것은 **학습 계산의 한 구현이 검산을 통과했다는 것**이며 코어 이해 향상은 여전히 미입증이다.
