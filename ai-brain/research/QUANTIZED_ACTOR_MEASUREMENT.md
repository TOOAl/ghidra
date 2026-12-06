# 자체 7가중치 행위자 순위기에서 측정한 양자화 대조 — Gemma/BitNet 아님

기준일 2026-11-08. 사용자가 Gemma 4 QAT와 BitNet 원리를 선택하여 측정을 요청했다. 이 환경에서 **두 원본 모델을 실행·양자화하거나 성능을 측정하지 않았다.** 아래는 기존 `ScopeActorStudent`와 같은 작성자 사례에 대한 작고 통제된 *원리 시뮬레이션*이다. 공식 Gemma/BitNet 수치로 일반화하면 안 된다.

훈련: 기존 18개 + 이미 보았던 중첩절 오류 4개 = **22개 작성자 사례**, 정답 도움 술어 위치 제공. 7차원 실수 순위기 400 스텝, 동일 초기화(영), 학습률(1), 제안된 4가지 모드:

- FP32 원래 순위기.
- PTQ Q4: FP32 훈련 후 현재 `quantize_tensor_int4`로 압축·복원.
- **QAT-like**: FP32 주가중치로 학습하면서 전방의 가중치만 같은 블록 Q4로 fake quantize하고 역전파는 항등 STE 근사. 원본 Gemma의 학습 절차/레이어별 정밀도/배포 GGUF와 다름.
- **ternary-like**: 처음부터 전방 삼진 `round(w/mean(abs(w)))` 및 행별 int8 입력으로 학습, 항등 STE 근사. 실제 BitNet의 BitLinear/커널/스케일 구조와 다름. 성능/속도 주장을 하지 않는다.

| 작성자 사례 | FP32 | PTQ Q4 | QAT-like Q4 | ternary-like |
|---|---:|---:|---:|---:|
| 기존 새 가족 6건 동시 행위자 정답 / 틀린 확답 | 6/0 | 6/0 | 6/0 | 5/1 |
| 사후 미학습 술어·조건 스트레스 4건 동시 정답 / 틀린 확답 | 2/2 | 2/2 | 2/2 | 3/1 |

**해석:** QAT-like가 PTQ보다 오류를 줄였다는 근거가 **없다**. 이 스트레스에서 ternary-like가 1건 더 맞았지만 기존 가족에서는 한 건을 틀렸고 모두 이미 작성자가 본 문장과 비슷하다. 소수 사례·한 번의 결정론적 초기화에서 일반화 또는 저비트 학습의 우월성을 선언할 수 없다. 4건 스트레스의 오답을 해결하지 못했으므로 두 후보 모두 운영 미채택. 전부 정답 술어를 사람이 제공했고 질문 표적도 파싱하지 않았으므로 **원문→전체 맥락 정확도가 아니다**.

**용량/수치:** 7개 FP32 가중치는 28바이트. 현재 블록32 Q4는 7개라도 32개로 패딩해 **20바이트**(FP32 스케일 포함)이며 7개의 실제 가중치 기준 저장 비용은 **160/7 ≈22.86 bit/weight**. 앞서 말한 5 bit/weight는 블록이 모두 차 있을 때만 해당된다. Q4로 복원한 PTQ와 QAT-like는 자기 원본 가중치에 대한 RMSE를 로그로 출력하지만, 가중치 RMSE가 의미 역할 동시 정답을 보증하지 않는다. 삼진 분기는 bitnet.cpp의 압축 포맷이나 메모리/속도 측정값이 아니다.

소스: Google [Gemma 4 QAT 발표](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/), [Gemma 4 보고서](https://arxiv.org/pdf/2607.02770v2), Microsoft [BitNet 모델 카드](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), [기술 보고서](https://arxiv.org/abs/2504.12285). 실제 모델은 그 아키텍처·자료·전용 실행기로만 측정해야 한다. 독립 한국어 검토 0건/승인 신규 자료 0건, 운영 설치 0건. `tools/test_quantized_actor_trial.py` 로컬 1건 및 `git diff --check` 통과, 원격 CI 미확인.
