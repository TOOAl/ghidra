# 독립 검토자에게 전달할 최소 묶음

`evaluation/attribution_reviewer_bundle_v1.zip` (SHA-256 `fd6b699e77b5039642aff7c5e7f3c540e9bba96bd0ffad94f3f99374bc479753`, 약 2.2 KB)을 만들었다. 포함 파일은 `README.txt`, 정답 없는 `prompts.json`, 빈 `responses_template.json`, 파일 해시 `manifest.json`뿐이다. 작성자 정답·모델 결과·저장소 경로는 포함하지 않았다. 작성자 사례 10건은 이미 개발에 노출됐으므로, 이 묶음으로 검토자 의견을 얻더라도 **새로운 홀드아웃 평가가 아니다**. 검토자가 저장소를 본다면 사실상 맹검도 아니다.

검토자에게 ZIP **파일만** 전달하고 기존 답안/연구 문서를 보여주지 않는다. 검토자가 기존 사례를 본 적이 있는지 기록하며, 근거 있는 `direct/reported/ambiguous/unknown` 의견을 되돌려 받는다. `tools/validate_attribution_review.py`로 응답의 형식·근거 구간만 확인한다. 의견 불일치를 그대로 보존하고 독립성은 별도 확인한다. 실제 화자는 수집 경로가 입증되지 않으면 계속 `unverified`다. 별도의 새 사례는 권리 확인과 독립 작성·라벨링이 필요하다.

`tools/test_attribution_reviewer_bundle.py`에서 ZIP의 재현 해시·파일 목록·정답 누락·미인증 표지를 확인했다. 현재 **실제 리뷰 0/10, 승인된 외부 사례 0건**. 테스트 1건과 `git diff --check` 로컬 통과; 원격 CI 미확인. 운영 설치 및 승격 차단 유지.
