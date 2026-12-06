# 자체 언어모델 개발 판단을 위한 첫 기준선

## 이번 단계의 산출물

- `contradiction_pilot.json`: 실제 금고 출처에서 파생한 12개 사례 + 단순 통제 4개.
- `tools/evaluate_readiness.py`: 출처 무결성 검사, 규칙 기준선, 자원 조사, 선택적 로컬 서버 조사.
- `tools/test_evaluation_readiness.py`: 수치·평가 상태·출처 검사 실패를 검증하는 테스트.

```sh
# ai-brain 폴더에서
python tools/test_evaluation_readiness.py
python tools/evaluate_readiness.py
# 설정된 로컬 엔드포인트의 준비 상태도 조사할 때만:
python tools/evaluate_readiness.py --probe-local
```

보고서는 `state/evaluation/readiness.json`에 저장되며 git에서 제외한다.
외부 다운로드·학습·모델 생성 요청은 하지 않는다. 모델 파일이 있다는 사실과 실제
실행 가능성은 구분한다. 외장하드를 사용할 PC에서도 같은 명령으로 측정해야 한다.

## 정답과 출처의 정직성

현재 16개 정답은 전부 **assistant_draft / pending_human**이다. 사람이 확인한
성능 수치는 아직 없다. review 메타데이터는 인증 기능이 아니며, 이름을 적는 것만으로
실제 검토를 증명하지 못한다. 검토자는 원문·주장·가정·예상 관계를 직접 확인해야 한다.

`source`의 파일·줄·해시·발췌는 실제 금고 원문이다. B 문장은 평가를 위해 만든
변형/바꿔쓰기다. 통제 사례는 A도 인공 문장이다. 원문 출처를 붙였다고 원문 주장의
현실적 진실성까지 입증된 것은 아니다. 기존 문서를 수정해서 모순을 주입하지 않는다.
출처 파일이 바뀌면 평가는 실패한다. 재검토 없이 해시만 갱신해서 통과시키면 안 된다.

모든 사례는 공개된 개발 파일럿이다. 미공개 시험·독립 검증·일반화 성능이라고
부르지 않는다. 문서 수가 작고 특정 주제에 편중돼 있으며, 같은 출처의 여러 사례는
독립 표본이 아니다. 향후 학습/평가 분리는 문장별 무작위 분리가 아니라 원문·주제·
유사 사례 계열 단위로 해야 한다. 사람이 확인한 새 평가 세트를 별도로 고정해야 한다.

## 현재 기준선이 측정하는 것

현재 `extract_assertion`으로 양쪽 주장이 비교 가능할 때만 관계를 판정한다.
다른 문맥이 **입력 메타데이터로 주어진** 사례는 context_difference로 분류한다.
따라서 이 분류의 성공을 문장에서 맥락을 스스로 이해한 능력이라고 부르면 안 된다.
알 수 없으면 needs_context다. 수치 단위의 의미와 같은 조건인지도 검토 대상이다.

보고서는 인공 통제/금고 파생 사례의 성적을 분리하고, 오탐·미탐 또는 보류·혼동표를
함께 출력한다. 모순 예측이 없으면 정밀도는 100%가 아니라 null(계산 불가)이다.
정답이 모순인데 보류한 경우 재현율 계산에서는 검출 실패로 센다.
정확도에 포함된 올바른 보류와 실질적인 모순 검출은 서로 다른 지표다.
전체 문서 줄 해석 비율도 별도로 보고하며 이는 의미 정확도가 아니다.

## 자원 조사의 범위

호스트 CPU·affinity, Linux cgroup-v2의 보이는 계층의 CPU quota·메모리 한도와
사용량, 저장 공간, 관측 가능한 NVIDIA GPU와 모델 파일 목록을 조사한다.
운영체제·권한·cgroup 버전에 따라 관측 불가가 남을 수 있다. null을 0이나 무제한
보증으로 해석하면 안 된다. GPU 도구가 없다는 것은 GPU가 없다는 증거가 아니다.
메모리 여유는 순간 관측 상한이며 안전한 모델 적재 예산이 아니다. 모델 가중치 외에도
실행기·KV 캐시·컨텍스트·다른 작업·학습 활성값·옵티마이저 메모리가 필요하다.

## 다음 의사결정 순서

1. 파일럿의 임시 정답과 숨은 가정을 사람이 검토하고, 어려운 실제 사례를 추가한다.
2. 목표 PC에서도 자원을 측정한다. 시험할 모델의 배포 출처·라이선스·파일 해시를 확인한다.
3. 같은 입력·출력 규약과 평가 세트로 기존 로컬 모델의 주장 추출 및 관계 후보 탐색을
   시험한다. 원문에 없는 근거 생성·인용 오류도 오답으로 측정한다.
4. 응답 시간·타임아웃·실패율·토큰량·프로세스 메모리/VRAM을 실제로 측정한다.
   현재 규칙 실행 시간과 LLM 생성 시간은 동등한 비용 비교가 아니다.
5. 기준선 측정 후 오탐·미탐·보류·지연·메모리 허용치를 합의하고 목표를 고정한다.
6. 그 후에만 기존 모델 사용 / 미세조정 / 좁은 자체 모델 학습을 비교 결정한다.
   현재 자료만으로 처음부터 범용 모델 학습을 권고하거나 비용을 확정하지 않는다.

현재는 로컬 언어모델이 없으면 LLM 실험을 `not_run`으로 남긴다. 규칙이나 mock
테스트 점수를 실제 LLM 성능으로 대신 보고하지 않는다.

## 공개 모델 도입 검토

누적 기능에서 도출한 필수 능력, 공식 공개 모델 후보, 라이선스 및 GitHub Actions
실제 추론 검증 조건은 [MODEL_ADOPTION.md](MODEL_ADOPTION.md)에 정리했다.
이는 모델 다운로드·실행·학습의 성공 기록이 아니다.

Claude/Fable의 공개 가중치와 출력 학습 권리는 별도 검토가 필요하다.
[CLAUDE_USE_REVIEW.md](CLAUDE_USE_REVIEW.md)의 역할 배정을 따르며,
현재 파일럿 정답의 사람 검토를 학습 데이터 사용 허가와 혼동하지 않는다.

## 근거 기반 자체 학습/언어 모델 연구

뇌과학과 AI 학습의 1차 자료 장부 및 가설별 실험 계획은
[../research/README.md](../research/README.md)를 참조한다. 초록 선별·전문 검토·
독립 재현·학습 이용 권한을 구분하며, 연구 자료를 자동 교재로 가져오지 않는다.

## 자연어 사람 검토 연결

`NATURAL_LANGUAGE_REVIEW.md`와 `natural_language_review.json`에 새로운 8개 검토 문항이 있다.
기존 16개와 별도이며 현재 승인 0개, 모델 실행 없음. 문장·시점·조건·비유·지시 대상·예외를 확인한다.
`tools/score_natural_language_review.py --predictions <별도 예측.json>`은 검토된 문항만 채점한다.
미검토, 내용 해시 변경, 누락/중복/추가 예측은 차단한다. 이 도구는 모델을 실행하지 않는다.
검토 레코드는 인증이 아니며 실제 사람의 명시적 응답 없이 승인으로 바꾸지 않는다.
정답을 공개한 개발 파일럿이므로 승인 후에도 독립 최종 평가나 학습 데이터로 자동 승격하지 않는다.
숫자 후속 결과와 실패 기록은 `../research/ROBUSTNESS_RESULTS.md`, `../research/FAILURE_REGISTER.md`에 있다.

## 한·영 대응 평가 초안 v2

- `BILINGUAL_CONTEXT_REVIEW.md` / `bilingual_context_review.json`: 6개 주제, 12개 상황의 ko/en 대응 문항.
- 사람 라벨 승인 0/12, 번역 동등성 승인 0/12. 기존 문항의 승인을 자동 상속하지 않는다.
- 함의 방향 A→B, 관계·정보 충분성·맥락 차이·누락 슬롯을 분리한다. 분류 체계 자체도 검토 대상이다.
- `tools/score_bilingual_context.py`: 공급된 예측의 언어별 지표·모순 오탐·언어 간 일치도를 산출. 모델 추론 도구 아님.
- `tools/test_bilingual_context.py`: 번역 미검토·어느 언어의 내용 변경·누락/중복 예측·축 불일치 차단.
- `tools/build_bilingual_review.py`: 초안 생성기. 기존 검토 파일 덮어쓰기를 거부한다.
- 영어 독해 자료: `../research/ENGLISH_READING_FOUNDATIONS.md`. 실제 영어 모델 학습/성능 향상은 미실행·미측정이다.

## 대화 검토 이후 수정안 r1

- `BILINGUAL_REVIEW_COMPANION.md`: 사용자 의견과 분석·교정 기록.
- `BILINGUAL_REVIEW_DIALOGUE.md`: 기록 시작 시점 이후 양쪽 대화 원문. 과거 전문 복원 아님.
- `BILINGUAL_REVISION_R1.md`: 원문/한·영 수정안/유지한 의미/추가 가정/검증 증거 대조.
- `bilingual_context_revision_r1.json`: 별도 schema 3, 라벨/번역 모두 pending_human. 승인 상속 없음.
- 현재 schema 2 채점 도구는 새 스키마를 거부한다. 수정안 평가·학습은 미실행이다.
- `tools/test_context_revision.py`: 6개 구조 테스트. 의미 동등성이나 영어 정확성 검증은 아니다.

## 수정안 r1 자체 점검

- `BILINGUAL_REVISION_R1_AUDIT.md`: A/B 영어 24문장의 구절별 대응, 반례/조건 변경 구분, 남은 위험.
- `bilingual_revision_r1_audit.json`: 대응 구절과 유한 세계 분석 결과. 형식화도 assistant 초안이며 문장에서 자동 추출한 의미가 아니다.
- 10개 형식화는 관계 후보와 일치, B03/B07은 명제 미지정으로 형식 검사 보류. 문맥 문장은 구절별 대응 검사 미완.
- `tools/test_context_audit.py`의 8개 검사는 누락/변경 감지·반례 구조·재현성·덮어쓰기 차단 검사다. 번역/현실 진실성 인증은 아니다.
- 독립 검토·라벨/번역 승인·모델 평가/학습은 수행하지 않았다.

## 문맥 설명 추가 점검 — 후속 상태

- `BILINGUAL_CONTEXT_INSTRUCTIONS_AUDIT.md` / `bilingual_context_instructions_audit.json`: 위 미완 항목이었던 문맥 12개의 구절 대응을 추가했다. 과거 보고서는 당시 상태로 보존한다.
- A/B 24문장과 문맥 12개 텍스트 단위의 구절 재조합 확인. 문맥 하나에는 여러 문장이 있을 수 있으며 36개의 단문이라는 뜻은 아니다.
- B04 each의 대응 범위와 B06 미분류 처리에 새 명료화 제안. r1 교체/승인 없이 별도 검토 필요로 남겼다.
- Cambridge 공식 검색 발췌는 의미 검토 보조 자료이지 독립 번역 승인이나 실제 사건 검증이 아니다.
- `tools/test_context_instructions.py` 5개 테스트 추가. 전체 관련 51개 테스트 통과는 의미 무오류 보증이 아니다.

## r2 두 문항 명료화 제안

- `BILINGUAL_REVISION_R2.md` / `bilingual_context_revision_r2.json`: B04/B06만 별도 r2 제안. r1 12문항 전체 교체 아님.
- B04 실행/종료 이벤트의 대응을 명시, B06 분류 완료 조건을 추가. 기존 조건보다 강해진 가정은 문서에 공개했다.
- B05는 표현을 바꾸지 않고 명시된 비유 문맥·의미 대응·남은 색 단서 차이를 별도 분석했다.
- schema 4로 기존 채점기는 거부. 라벨/번역 모두 pending_human, 승인 상속/모델 실행/학습/현실 검증 없음.
- `tools/test_context_revision_r2.py` 6개 추가. 관련 57개 통과는 의미 검증/독립 승인 증명이 아니다.

## B04 관계별 가상 사례와 과제 분리

`B04_RELATION_SCENARIOS.md`: 동일 코드/공유 요청/수집 계층/재시도/시간 겹침/중복 로그의 6사례. 코드 충돌·연관·원인·실제 정확성 질문을 분리한다. B04-F는 U 귀속을 제거하여 값 충돌만 좁게 검사하는 별도 문구 제안이며 원문과 동등한 과제라고 하지 않는다. 원본·r2·승인 JSON 유지. 실제 실행/모델 평가/자동 인과 검증 없음.

## 최소 로컬 모델 연결 도구

- 절차·권리·외장하드 복사·보안 한계: `LOCAL_MODEL_PILOT.md`.
- 고정 입력/예산: `local_pilot_protocol.json`. 데이터셋 SHA-256을 고정한다.
- 사용자 검토용 템플릿: `local_model_manifest.example.json`. 실제 승인/모델 포함 아님.
- `tools/run_local_model_pilot.py`: 기본 preflight, 명시적 --execute에서만 검증된 로컬 llama-server 실행. 기존 서버/외부 API/규칙 fallback 없음.
- `tools/test_local_model_pilot.py`: 신규 22개 테스트. 가짜 artifact/응답을 쓰므로 LLM 실행 증거 아님.
- 실제 preflight는 manifest 미지정으로 차단. 실제 GGUF 추론/학습/성능 채점 미실행.
- 이번 검증 명령으로 신규/기존 11개 테스트 파일 총 106개 통과(그중 portability 단위 8개, runtime audit 19개). 전체 프로젝트/실기 이식 검증 완료가 아니다.
- 영수증/원시 응답: `state/local_model_runs/`, Git에서는 제외하되 개인 외장하드 복사에는 보존.

## 코어 이해 능력의 별도 기준선

`tools/run_understanding_probe.py`는 실제 현재 parser를 입력만 받는 하위프로세스에서 실행해 공개8문항의 assistant초안참조와 대조합니다. 목적/계획/학습은 아직 미평가입니다. 사람검증정확도/holdout/능력개선으로 보고하지 않습니다. 상세 `research/UNDERSTANDING_PROBE_BASELINE.md`, 결과 `UNDERSTANDING_PROBE_BASELINE.json`.
