# GitHub 제3자 모델 가중치 배포 조사

조사 기준일: 2026-11-08. GitHub API/gh를 사용했다. 검색은 비포괄적이며 검색 결과 없음은 GitHub 전체 부재의 증거가 아니다. 모델 실행/설치/학습은 하지 않았다.

## 1. 실제 GGUF 바이너리 수신 확인

저장소: https://github.com/mozilla-ai/llamafile
파일: https://github.com/mozilla-ai/llamafile/blob/334e66444a96d5429fd2d667301bd067029b1eb5/models/TinyLLama-v0.1-5M-F16.gguf

GitHub Contents API의 raw 응답으로 전체 10,008,160 bytes 수신. GGUF magic, version3, tensor_count75 확인. SHA256 c0425ad47400ab633ed323cb6b64c84d7f1369c8f5c69108136f4fcef2ddee43. Git blob SHA1 28bb685441859488bf3221c7dab19d4397495e9d 일치. 실행하거나 텐서전체 의미를 검증하지 않았다. 파일명상5M의아주작은모델로, 우리한국어언어모델의품질후보로추천한것이아니다. 라이선스/훈련출처/능력 별도미검증. 응답바이트는메모리에서검사했으며저장소에가중치를추가하지않았다.

확인한것: GitHub에서실제모델형식바이너리를전달받을수있는사례가존재한다. 확인하지않은것: 최신한국어모델품질, 안전한실행, 우리두뇌의성장.

## 2. Qwen 가중치용 LFS 포인터 확인 (실제 LFS 객체 수신 미검증)

https://github.com/DEXTR-GROUP/QwenWeights/blob/main/control/qwen2.5-0.5b/model.safetensors

Git파일은134bytes의LFS포인터다. pointer 선언내용:
- oid sha256:88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342
- size 988097824

가중치추적설정이존재하는사례다. 약988MB의실제객체다운로드/접근허가/LFS저장유효성은이번에확인하지않았다. 포인터가있다고실제다운로드성공으로보고하지않으며, 반대로가중치배포가능성이없다고단정하지도않는다. 제3자변형여부/라이선스/공식가중치일치미검증.

## 3. 확장자만 모델인 경로·링크 사례

- https://github.com/nihilistau/shannon-prime-engine/blob/69c13fe3f9be7d96d628b29de8edfd1c6ebcb050/bench/Qwen3-0.6B-Q4_K_M.gguf
  API/블롭에서49bytes의로컬Windows경로문자열확인. GGUF바이너리아님.
- https://github.com/sxz0/AdaptFM/blob/88d90f9cd12b023ce8d2d900e39e227db5985363/qwen-weights-q4km.gguf
  40bytes의로컬 /data/models/... 경로문자열. Qwen3.5 이름이있어도파일실체아님.
- https://github.com/TOT-JIN/aiops-learning/blob/eb822c4c26f9077dffa5b9290040fb11ff9523f8/week08/ollama/qwen2-7b-instruct-q4_k_m.gguf
  101bytes의ModelScope 다운로드 URL 텍스트. GitHub호스팅가중치아님.
- https://github.com/va415988-glitch/Brasa-IA-07-10-2026/blob/8b79390a6f3b831e675122480947c8864ae50f0c/model/checkpoints/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
  173bytes의로컬HuggingFace캐시경로문자열.

## 최신 Qwen과 릴리스 확인 한계

Qwen3.5/Qwen3.8의.gguf코드검색도수행. Qwen3.5검색결과에포함된위AdaptFM은경로텍스트였다. Qwen3.8검색결과는이번검색에서0건. 이는검색색인/질의범위의결과일뿐GitHub전체배포부재증명아님.

zuza-chat/models, Dadhichi-Sarker-Shayon/SmolLM2-360M-GGUF, Dadhichi-Sarker-Shayon/DeepSeek-Coder-1.3B-Base-GGUF, DEXTR-GROUP/QwenWeights, an664/local-model-archive의릴리스API도확인했으나반환된릴리스목록은비어있었다. 설명의releasehub만으로릴리스첨부실체를확정하지않는다.

## 결론과 다음 경로

'GitHub에서가중치를확보할수없다'는일반결론은부적절하다. 실제GGUF수신사례와Qwen LFS포인터사례를찾았다. 다만현재우리가원하는최신한국어모델의실제가중치수신은아직확인못했다. 다음은Qwen LFS실제객체접근가능성/출처/해시/라이선스확인이다. 단순링크/경로/포인터/실제수신/실행/언어품질을구분해단계별로보고해야한다.

## 후속: Qwen LFS 다운로드 접근 검사

공개 LFS batch 다운로드 요청은 HTTP403 / Resource not accessible by integration으로 실패했다. 현재 통합 권한의 요청 실패이지 객체가 전 세계 어디에서도 없다는 증거는 아니다. GitHub Contents 메타데이터는 988097824 bytes와 media.githubusercontent.com 다운로드 주소를 보고했다. 이 호스트는 현재 허용된 외부접속 목록에 없어 접속하지 않았다.

허용된 api.github.com의 raw Contents에 Range bytes=0-1023을 요청해 응답 앞부분만 검사했다. HTTP200, Content-Length134, 실제134bytes의 LFS포인터였다. 포인터의해시/크기는이전기록과같았지만가중치를받은것은아니다. Range요청이반영된206응답도아니었다. 리다이렉트는허용호스트밖으로따라가지않도록제한했다.

결론: GitHub에다운로드메타데이터는있지만현재환경에서이약988MB Qwen객체의실제다운로드가능성은확인하지못했다. 전체파일다운로드/가중치해시검증/모델실행안함. 관측 evaluation/QWEN_LFS_AVAILABILITY.json. API관측기록이며언어능력검사아님.
