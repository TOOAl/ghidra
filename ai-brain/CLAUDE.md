# 🧠 ai-brain — Claude 프로젝트 참조

한 페이지 요약. 상세 규칙은 `AGENTS.md` 참조.

---

## 궁극적 목표

외부 모델 의존 없이 **CPU-only 환경에서 학습 가능한 4비트·8비트 양자화 AI 두뇌(`.sbrain`)**를 외장하드 내에서 주조. 한국어 중심 다언어(ko/en/zh/ja/ru) NLI·STS·감성 분석 추론 API 서버.

---

## 핵심 제약사항

| 항목 | 규칙 |
|------|------|
| **자원** | GPU 없음. CPU-only 학습·추론. 배치·에포크·모델 크기 과대 금지 |
| **의존성** | `requirements.txt` 8개 직접 의존성만 버전 고정 (torch, fastapi, uvicorn, pydantic, pytest, numpy, huggingface_hub, mypy, ruff) |
| **표준 라이브러리** | 보안 스캐너·감사 스크립트는 순수 Python 표준 라이브러리만 사용 |
| **정직성** | 달성하지 못한 목표를 "완료"로 표시 금지 |

---

## 저장소 구조 (ai-brain/)

```
api_server.py          # FastAPI API 서버 (인증·검증·보안 헤더 적용)
brain_engine/
  auth.py              # 인증·인가 (API 키, JWT HS256, RBAC: admin/user)
  input_validation.py  # SQL/XSS/경로 traversal 방어, Pydantic validator 팩토리
  model.py             # HybridRuleNeuralModel (신경망 인코더)
  cognitive_cycle.py   # 인지 사이클 (8단계)
  brain_orchestrator.py
  logical_reasoner.py
  semantic_memory.py
  online_learner.py
scripts/
  owasp_audit.py       # OWASP Top 10 (2021) 감사
  secret_scan.py       # 시크릿 스캐너 (gitleaks 대체)
  dependency_audit.py  # pip-audit 의존성 취약점 스캔
tests/                 # pytest (전체 555개 테스트)
requirements.txt       # 버전 고정 의존성
mypy.ini               # mypy 설정
ruff.toml              # ruff 린트 설정
```

---

## 필수 검사 (커밋 전)

```bash
# 1. 전체 테스트 (555개 모두 통과 필수)
python -m pytest tests/ -q

# 2. mypy 타입 체크 (신규/수정 파일 0 오류)
python -m mypy api_server.py brain_engine/auth.py brain_engine/input_validation.py scripts/*.py

# 3. ruff 린트 (자동 수정 후 0 오류)
python -m ruff check --fix api_server.py brain_engine/ scripts/ tests/

# 4. 시크릿 스캔 (대상 디렉토리만)
python scripts/secret_scan.py <대상_디렉토리>
```

---

## 보안 규칙 (OWASP Top 10 2021)

- **모든 엔드포인트** (`/health` 제외) 인증 필수: `Depends(require_auth)` 또는 `Depends(require_role(ROLE_ADMIN))`
- **모든 사용자 입력**: `validate_text_input()`로 SQL/XSS/경로 traversal 차단
- **모든 API 요청 모델**: `field_validator` 적용 필수
- **평문 시크릿 하드코딩 금지** (테스트 데이터 포함)
- 보안 헤더: `X-Content-Type-Options`, `X-Frame-Options`, `HSTS`, `CSP`

---

## 코딩 conventions

- Python 3.11, 타입 힌트 필수, 한글 docstring 필수
- 함수 50줄 이하 권장, 100줄 초과 시 분할
- import 순서: stdlib → 서드파티 → 로컬 (각 그룹 내 알파벳 순)
- f-string 우선, `pathlib.Path` 사용, bare `except` 금지
- 매직 넘버 금지 → 상수 명시 (`MAX_TEXT_LENGTH = 2000`)

---

## 테스트 규칙

- pytest, `tests/test_*.py`, `test_<기능>_<시나리오>` 명명
- FastAPI 엔드포인트는 `TestClient` (실제 서버 미가동)
- 인증 필요 엔드포인트는 `auth_headers` 픽스처 사용
- CPU-only, 외부 네트워크 호출 금지 (오프라인 실행 가능)
- 신규 모듈 테스트 커버리지 90% 이상

---

## 브랜치 및 커밋

- 브랜치: `arena/b72e98e3-ghidra` (다른 브랜치 생성/푸시 금지)
- 커밋 메시지: `[우선순위 N] <요약>\n- 세부사항...`
- 커밋 전: `git status`로 작업 파일만 스테이징 (vault, data, state 파일 제외)

---

## Phase 4 진행 현황

1✅ 입력값 검증  2✅ 패키지 취약점  3✅ 보안 스캔  4✅ OWASP 감사  
5✅ 인증·인가  6✅ 타입 체크(mypy)  7✅ 린트(ruff)  8🔄 규칙 파일(이 문서)  
9✅ cleanlab  10✅ 데이터 누수  11✅ 대표성·편향  12✅ Baseline  13✅ 슬라이스 평가

---

## Phase 5 (계획)

1✅ 문서 정비  2✅ .sbrain 포맷 표준화  3✅ 모델→.sbrain 변환  4✅ 추론 엔진 통합  5✅ 외장하드 독립 실행형 추론 도구  6✅ Wiki RAG 연동(로컬)  7⏳ 온라인 학습 루프  8⏳ 다언어 검증  9⏳ 통합 테스트  10⏳ 배포 패키지화

---

**업데이트**: 2026-12-08 | 브랜치: `arena/b72e98e3-ghidra`
