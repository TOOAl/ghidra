# 공개 학습 도구 검토 — 2026-11-08

조사 범위: 각 GitHub 저장소 설명과 API 저장소 수준 라이선스 필드, 현재 프로젝트의 `tiny_text_model.py`, `role_text_learner.py`, `requirements-text-pilot.txt`를 비교. GitHub 페이지에는 현지 날짜보다 미래로 보이는 변경도 나타나므로 최신 커밋의 시점·내용에 기대는 주장은 제외한다. 외부 코드·자료·가중치를 다운로드하거나 학습에 넣지 않았다. 저장소 라이선스는 데이터셋·모델 가중치·의존성·제3자 파일의 허가를 대신하지 않는다.

| 후보 (공식 저장소) | 확인한 저장소 수준 표시·아이디어 | 우리 현재 모델과 적합성 / 검증 전 위험 |
|---|---|---|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | MIT; 작은 GPT의 훈련·평가와 CPU 축소 실험 예시 | 문자 다음 글자 MLP와는 다른 아키텍처. 속도·정확도 향상은 미검증. 학습 자료/토크나이저/연산 예산 따로 필요 |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Apache-2.0; 사전학습·미세조정·평가 레시피와 메모리 절감 기법 | 큰 Transformer와 GPU/기반 모델이 있을 때 검토. 지금 NumPy 소형 모델에 곧바로 LoRA를 붙여 효과를 낼 수 없음 |
| [PEFT](https://github.com/huggingface/peft) | Apache-2.0; 매개변수 효율적 미세조정 | 적법한 기반 모델·훈련 예산 확보 전에는 보류. 적은 학습량은 곧 의미 정확도 향상이 아님 |
| [torchtune](https://github.com/pytorch/torchtune) | API 조회 시 `meta-pytorch/torchtune`으로 이동, BSD-3-Clause 표시; 사후 학습 라이브러리 | PyTorch 모델과 GPU 등 사전 조건 확인 필요, NumPy MLP에 직접 적용 불가 |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | MIT; 언어 모델 공통 평가 틀 | 평가 인터페이스/오류 추적 참고. 자체 의미역·인용·부정·실제 코드 과제를 그대로 평가할 준비된 독립 자료라는 뜻 아님 |

**우선순위:** (1) 데이터 권리와 중복/누출 검증, 작업 유형별 평가와 독립 새 과제 확보 → (2) 고정된 예산에서 현재 모델 대비 구조·목표함수 대조 → (3) 근거가 있을 때만 다른 훈련 프레임워크/적법한 기반 모델 도입. 빠른 학습을 '같은 시간을 들여, 미노출 과제의 답한 비율과 답 중 오답 비율이 함께 좋아짐'으로 측정한다. 전체 정확도·학습 손실 하나만으로 의미 이해를 선언하지 않는다.

이번 적용: `brain_engine/split_overlap_audit.py`는 문장 NFC/공백 정규화 후 SHA-256으로 학습/평가 문장 **정확 일치**를 찾아낸다. `tools/test_split_overlap_audit.py`의 3개 테스트가 통과했고 CI 회귀 단계에 연결했다. 겹침이 없어도 바꿔쓴 문장·같은 인물/사건/템플릿·이미 노출된 평가·데이터 권리는 발견할 수 없다. 이 도구는 학습 이전의 작은 방어선이지 성능 개선이나 독립 평가 인증이 아니다.
