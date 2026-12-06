# H1a 모델·Adam 저장/재개 검증

## 상태와 갱신 회계

`brain_engine/h1a_checkpoint.py`에 연구용 단일 파일 저장/복원을 구현했다. 기존 H1a 모델과 공용 Adam 코드는 변경하지 않았다. 운영 코어 연결이나 언어 학습 실행기도 추가하지 않았다.

이번 검사는 실제 optimizer.apply를 호출했다. **수치 fixture에 대한 시험용 갱신17회**, 의미 학습 실행0회다. 갱신이 전혀 없었다고 표현하지 않는다. 입력은 짧은 합성 문자열과 임의의 span/NULL target으로, 의미 정답·전이 성능을 주장하지 않는다. 이전 턴의 무갱신 초기 모델 검사와 이번 갱신 검사를 구분한다.

## 1. 함께 보존하는 상태

단일 NPZ에 pickle 없이 다음을 담는다.

- 모델 가중치 전체.
- embedding/hidden/head 크기, 본문·질문 byte 제한.
- Adam의 rate/beta1/beta2/epsilon, 누적 step, 파라미터별 m과 v.
- 호출자가 제공한 순서 있는 입력 stream의 SHA256과 다음 example index.
- H1a 모델·Adam·저장 코드의 소스 SHA256과 NumPy 버전.
- 현재 forward/optimizer에 확률적 처리가 없다는 상태 표기.

가중치만 저장하면 Adam의 다음 갱신이 이어지지 않을 수 있다. 입력 순서/커서도 맞아야 한다. stream fingerprint가 현재 입력과 다르면 복원을 거부한다. 단, 해시의 대상 stream을 올바르게 구성했는지와 커서가 실제 수행 위치인지는 호출자 책임이며 자동 인증하지 않는다.

모델 입력·정답·개인정보는 checkpoint에 저장하지 않는다. 이번 fixture 파일은 테스트용 임시 디렉터리에서 생성·복원 후 삭제했다. 지속 보존한 것은 코드·실행 로그·해시·검증 결과다. 재현 대상 의미 학습 모델이 생긴 것은 아니다.

## 2. 연속 실행과 중단·재개 비교

작은 모델(embedding2, 방향별hidden2, head3)과 동일한 초기 seed에서 다음을 비교했다.

- 경로 A: 정해진 수치 입력6개를 연속 갱신.
- 경로 B: 앞3개 갱신 → 단일 파일 저장 → 새 모델/optimizer 객체로 로드 → 저장된 커서부터 나머지3개 갱신.

이번 로컬 실행에서 다음이 **배열 단위 정확히 일치**했다.

- 단계별 손실 목록.
- 최종 모든 가중치.
- Adam의 m/v/step과 하이퍼파라미터.
- 시험 입력의 최종 예측 log probability.

별도 음성 대조에서는 같은 가중치를 로드하되 Adam을 초기화했다. 다음 한 번의 갱신 후 정상 재개와 가중치가 달라짐을 확인했다. 이 차이는 실제 언어 능력 하락/상승의 판정이 아니라 갱신 경로 차이다.

갱신 합계: 연속6 + 중단/재개3+3 =12회, Adam 초기화 대조의 준비3+비교1+1=5회, 총17회.

## 3. 실패 검출과 저장 범위

로드 시 다음을 거부한다.
- 소스/NumPy 버전 불일치, 지원하지 않는 checkpoint 버전.
- 입력 stream fingerprint 불일치 또는 부적절한 cursor.
- 배열 키 누락/추가, shape/dtype 불일치, NaN/무한대, 음수 Adam 2차 모멘트.
- 잘못된 optimizer 하이퍼파라미터나 과도한 선언 파라미터 규모.

소스가 바뀌면 기존 checkpoint를 조용히 현재 코드로 해석하지 않는다. 마이그레이션은 아직 구현하지 않았다. 이 보수적인 정책이 장기 호환성 해결을 뜻하지는 않는다.

저장은 같은 디렉터리의 임시 파일에 전체 상태를 쓰고 file fsync 후 os.replace한다. replace 실패를 주입한 검사에서는 기존 snapshot 바이트가 그대로 남았고 임시 파일이 정리됐다. 저장 전 잘못된 상태도 기존 파일을 덮어쓰지 못하게 했다.

**한계:** 단일 writer와 신뢰된 로컬 연구 파일을 전제로 한다. 동시 writer 잠금·악의적 NPZ/압축 폭탄 방어·서명/진위 확인은 없다. 유한한 수치가 다른 유한 수치로 변조된 모든 오류를 자동 검출하는 것도 아니다. file fsync+rename 검사만으로 정전/디스크 고장/파일시스템 전체 내구성을 보증하지 않는다. 디렉터리 fsync나 실제 강제 종료 시험은 하지 않았다.

## 4. 실제 검사와 산출물

- `brain_engine/h1a_checkpoint.py`
- `tools/test_h1a_checkpoint.py`: 새 검사7개.
- `state/language_understanding/h1a_checkpoint01/TESTS.txt`: 이번 전체 실행 로그.
- 같은 폴더 `verification.json`: 갱신 횟수, 비교 결과 요약, 소스/로그 SHA256.

실행:

```
OPENBLAS_NUM_THREADS=1 .venv/bin/python ai-brain/tools/test_h1a_checkpoint.py -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python ai-brain/tools/test_h1a_span.py -v
.venv/bin/python ai-brain/tools/test_h1_io_contract.py -v
```

새7 + 모델10 + 계약8 = **25개 로컬 unittest 통과**. 새 두 파일 py_compile과 git diff --check도 통과했다. 기존 NumPy workflow에 checkpoint 검사를 등록했으나 원격 CI는 실행하지 않았다.

이번 검사는 동일 소프트웨어 환경의 같은 Python 실행 안에서 저장 파일을 새 객체로 로드한 비교다. 별도 프로세스/다른 CPU·BLAS·OS·NumPy 버전 간 bitwise 동일성을 입증하지 않았다. forward에 dropout이 없고 입력 순서가 미리 정해져 있어 sampler RNG도 쓰지 않았다. 확률적 학습이나 외부 메모리를 도입하면 추가 상태 계약이 필요하다.

## 5. 다음 학습 단계의 경계

기초 계산과 저장/재개가 준비됐지만 언어 자료·독립 의미 검토·노출 분할·예산·채택 기준은 미결이다. 다음에는 소수 자료의 의미 타당성과 역할/질문/문형 분할을 먼저 검토하고, 개발 fitting과 전이를 구별하는 사전 프로토콜을 정해야 한다. 수치 fixture의 손실 감소나 저장 복원을 ‘이해가 성장함’으로 보고하지 않는다.
