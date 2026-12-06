# GitHub 배포 Qwen GGUF 검토: 원본 대조 성공, 파일 전송 실패

2026-11-08. 사용자가 YouTube에서 본 것으로 기억하는 GitHub/허가 모델 경로를 확인해 달라고 요청했다. 웹 검색의 [llama.cpp 유튜브 튜토리얼](https://www.youtube.com/watch?v=R_CRG4e5EJQ) 설명은 **실행기를 GitHub에서, 모델은 Hugging Face에서** 받도록 안내한다. 영상의 존재/설명은 가중치의 라이선스·성능 증거가 아니다.

GitHub에서 [YingFengYou/share의 2026-10-27 릴리스](https://github.com/YingFengYou/share/releases/tag/qwen3-0.6b-q8_0)를 찾았다. 자산명 `Qwen3-0.6B-Q8_0.gguf`, 크기 **639,446,688 바이트**, GitHub 자산 digest `sha256:9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`. 이 값은 [Qwen 공식 GGUF 파일 페이지](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf)의 Xet 파일 **SHA-256와 동일**하다. [공식 GGUF 저장소](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/main)에는 LICENSE도 존재한다. GitHub 릴리스는 제삼자의 **재배포**이며 Qwen 공식 GitHub 릴리스가 아니다. 동일 SHA가 실제 다운로드 파일에서도 나오면 바이트 동일성을 검증할 수 있지만 아직 파일을 받아서 계산하지 않았다. 모델의 전체 훈련 데이터 권리/한국어 능력·현실 정확성을 이로써 인증하지 않는다.

실행기 후보는 [ggml-org/llama.cpp b12000 릴리스](https://github.com/ggml-org/llama.cpp/releases/tag/b12000), 게시 2026-10-30, CPU Ubuntu x64 자산 약 22.85 MB, GitHub 자산 digest `sha256:c56588b49ed4be846b115188407ea2b601fa3a5c30b8c25ad60e8344dfc7a4fd`이다. **이 자산을 `gh release download`와 GitHub API Accept octet-stream으로 받으려 했으나** 두 경로 모두 `release-assets.githubusercontent.com`으로 리디렉션되어 `EOF`로 실패했다. 이는 현재 허용 호스트 목록에 없는 도메인이다. 모델 639 MB 자산도 동일한 GitHub release delivery 계열이므로 다운로드 성공을 단정할 수 없다. 파일 우회·미러 변환·네트워크 제한 변경을 시도하지 않는다. 로컬에 모델/실행기 파일이 없고 추론을 실행하지 못했다.

향후 접근 가능한 합법 경로 또는 사용자가 제공한 동일한 원본 GGUF/라이선스/실행기 파일이 있을 때만 **오프라인 SHA-256 직접 계산→원본 대조→저장소 밖 격리 실행→작성자 스모크 테스트**를 진행한다. 실제 독립 한국어 검토 0건, 승인 신규 평가 사례 0건, 운영 가중치 설치 없음. 위의 GitHub metadata/웹 내용은 외부 자료를 학습·운영에 도입했다는 뜻이 아니다.
