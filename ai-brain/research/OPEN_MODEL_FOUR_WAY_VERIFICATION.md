# 모델별 네 가지 검증: 비용·파일 권리·로컬 자원·우리 과제 성능

기준일 **2026-11-08**. 질문의 각 모델을 같은 기준에서 대조한다. 웹의 발표·모델 카드와 이 샌드박스 관측을 구분한다.

| 후보 | 무료/오픈 가중치 | 라이선스·출처/무결성 | 현재 3.8 GiB RAM/2 CPU의 로컬 추론 | 전체 맥락·환각 평가 |
|---|---|---|---|---|
| Qwen3-0.6B | 공식 가중치 공개 | [공식 파일 SHA](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/model.safetensors) `f47f…874b`; 로컬 복제 파일을 별도 `sha256sum`으로 재확인해 **일치**. 모델 카드의 Apache-2.0, 제삼자 GitHub 복제본 출처 기록됨. | BF16 파일 **1,503,300,328 B ≈1.40 GiB**, 관측 가용 RAM 약 3.44 GiB보다 작음. 로더·KV cache 등 추가 요구 미측정; 실행 **안 함**. | 독립 한국어 시험 0건, 정확도 미측정. |
| Gemma 4 E2B | [Google 공식 Gemma 4 안내](https://developers.googleblog.com/bring-state-of-the-art-agentic-skills-to-the-edge-with-gemma-4/)의 공개 가중치; 무료 다운로드와 무료 API는 별도 | [공식 모델 카드](https://huggingface.co/google/gemma-4-E2B-it)와 [Apache-2.0 약관](https://ai.google.dev/gemma/docs/gemma_4_license) 확인. **E2B는 2.3B effective/임베딩 포함 총 5.1B**로 Qwen 0.6B보다 크다. 파일별 체크섬/수령·허가된 4-bit 재포장본은 미검증. | 공식 BF16 파일 약 **10.2 GB**로 관측 RAM보다 큼. 특정 양자화본은 미측정·실행 안 함. | 공식 벤치마크 수치는 우리 사건/질문/출처 평가 성능이 아님. 독립 시험 0건. |
| Hermes 4 14B | [Nous 공식 모델 카드](https://huggingface.co/NousResearch/Hermes-4-14B): Qwen3-14B 기반 공개 가중치, 카드/미러상 14B 계열 Apache-2.0 표기. 다른 크기 70B/405B는 기반 및 조건 별도 | [공식 파일 목록](https://huggingface.co/NousResearch/Hermes-4-14B/tree/main)에 BF16 약 4.7~5 GB × 6개. 검토 시 목록에 별도 LICENSE 파일 보이지 않아 **모델별 권리 확인 미완료**. 파일 SHA/다운로드 미검증. | BF16 약 29.5 GB로 관측 RAM보다 큼. 양자화하면 줄지만 정확 파일/메모리·성능 미검증. 실행 안 함. | 독립 시험 0건. 도구 사용 표방은 진실성 인증 아님. |
| 'Gemini Hydrogen' | **기준일에 출시를 확인할 수 없음.** 검색에 나타나는 [Google 공식 모델 카드](https://deepmind.google/models/model-cards/gemini-4-hydrogen/)는 게시일이 **2026-11-12**로 기준일보다 미래다. 이를 11-08 시점의 출시/무료 티어 사실로 보고하지 않음. | 가중치·라이선스·비용/무료 제공을 기준일에 확인하지 못함. | 로컬 파일 없음·추론 불가. | 성능 미측정. |

## 검증 작업 내역과 남은 조건

현재 샌드박스에서 별도의 `sha256sum ai-brain/.cache/isolated_model/model.safetensors` 실행 결과는 Qwen 공식 게시 SHA와 일치했다. 파일은 제외된 `.cache`에 있으므로 다음 환경까지 남는다고 보장하지 않는다. Qwen 가중치의 사용허가와 우리가 새로 도입할 **평가 원문의 개별 권리**는 다른 문제다. 모델 사용 허용만으로 평가 데이터 도입/학습 승인이 되지 않는다.

**실제 한국어 전체 맥락 이해 검증은 아직 불가:** 이 환경에 검증된 로컬 실행기가 없고 공식 평가용 독립 주석 0건/권리 확인된 새 자료 0건. 현재 점수는 만들지 않는다. 다음에 실행기/모델을 격리 설치해 스모크 테스트를 하더라도 작성자 문제는 독립 검증으로 보고하지 않고, 답변율/근거 없는 확답/질문 표적/보고·부정·조건/신원 실제 인증을 분리한다. 운영 가중치 설치·승격 금지 유지.
