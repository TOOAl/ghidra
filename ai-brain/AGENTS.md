# 🧠 ai-brain 프로젝트 규칙서 (AGENTS.md)

이 파일은 `ai-brain/` 디렉토리에서 작업하는 모든 AI 에이전트(그리고 사람 개발자)가 준수해야 할 규칙, 프로젝트 목표, 설계 제약사항, 코딩 conventions, 보안 요구사항을 명시합니다.

---

## 1. 궁극적 목표

> **"데이터센터 없이, 내 외장하드 안에서 자라나는 살아있는 나만의 양자화 AI 두뇌"**

외부 모델을 통째로 내려받아 빌려 쓰는 대신, **외부 모델의 골격 설계 원리만 해부해 참고**하고 **자체 위키 지식으로 직접 4비트·8비트 양자화 두뇌(`.sbrain`)**를 주조하는 것이 궁극적 목표입니다.

- **외부 의존 최소화**: 외부 LLM/API 호출 없이 로컬에서만 동작
- **CPU-only 환경**: GPU 없이도 학습 및 추론이 가능해야 함
- **자원 효율적**: 막대한 자원 소모 회피, INT4/INT8 양자화로 모델 크기 축소
- **한국어 중심 다언어**: ko, en, zh, ja, ru 5개 언어 지원

---

## 2. 저장소 구조 (ai-brain/)

```
ai-brain/
├── api_server.py              # FastAPI 추론 API 서버 (인증, 검증, 보안 헤더 적용)
├── brain_engine/              # 핵심 두뇌 엔진 모듈
│   ├── auth.py                # 인증·인가 (API 키, JWT HS256, RBAC)
│   ├── input_validation.py    # SQL/XSS/경로 traversal 방어, Pydantic validator 팩토리
│   ├── model.py               # HybridRuleNeuralModel (신경망 인코더)
│   ├── cognitive_cycle.py     # 인지 사이클 (8단계)
│   ├── brain_orchestrator.py  # 오케스트레이터 (파이프라인 조정)
│   ├── logical_reasoner.py    # 논리 추론 및 모순 탐지
│   ├── semantic_memory.py     # 의미 기억 (PPMI, 코사인 유사도)
│   ├── online_learner.py      # 온라인 학습 (적응 신호, 재학습 트리거)
│   └── ... (그 외 모듈들)
├── scripts/                   # 유틸리티 스크립트
│   ├── owasp_audit.py         # OWASP Top 10 (2021) 감사 스크립트
│   ├── secret_scan.py         # 시크릿 스캐너 (gitleaks 대체, Python 기반)
│   └── dependency_audit.py    # pip-audit 기반 의존성 취약점 스캔
├── tests/                     # pytest 테스트 (전체 555개 테스트)
├── config/                    # 설정 파일 (brain_config.json 등)
├── models/                    # 학습된 모델 파일 (.pt, .sbrain, ONNX)
├── data/                      # 학습/평가 데이터 (KLUE, KorNLI, KorQuAD 등)
├── scripts/                   # 보안·의존성 감사 스크립트
├── docs/                      # 추가 문서
├── requirements.txt           # 직접 의존성 (버전 고정, 8개 패키지)
├── mypy.ini                   # mypy 정적 타입 체크 설정
├── ruff.toml                  # ruff 린트 설정
└── owasp_audit_report.json    # OWASP 감사 보고서
```

---

## 3. 작업 제약사항 및 설계 원칙

### 3.1 자원 효율성 (최우선)

1. **CPU-only 환경에서 학습 가능해야 함** — GPU 의존 코드 작성 금지
2. **막대한 자원 소모 회피** — 배치 크기, 에포크 수, 모델 크기를 과도하게 키우지 않음
3. **양자화 우선** — INT4/INT8 양자화로 모델 크기 축소 (예: 5.7 MB → 1.4 MB, 74.7% 감소)
4. **의존성 최소화** — `requirements.txt`에 직접 의존성만 버전 고정 (torch, fastapi, uvicorn, pydantic, pytest, numpy, huggingface_hub, mypy, ruff)

### 3.2 구조 단순화

1. **언어별 코드 복사 금지** — 언어 차이는 JSON/설정 파일로만 처리, 코어는 공유
2. **거대한 메서드 금지** — 하나의 함수가 100줄 초과 시 분할
3. **실험 파일 방치 금지** — untracked 실험 파일은 주간 단위로 정리 (유용한 것만 `brain_engine/`에 편입, 나머지는 삭제)
4. **의존성 최소화** — 불필요한 라이브러리 추가 금지, 기존 스택 내에서 해결
5. **정직성 우선** — 달성하지 못한 목표를 "완료"로 표시하지 않음

### 3.3 보안 (OWASP Top 10 2021)

모든 API 엔드포인트는 다음 보안 요구사항을 준수해야 합니다:

| OWASP 항목 | 대응 방안 |
|-----------|----------|
| A01 Broken Access Control | 모든 엔드포인트에 인증 의존성 적용, RBAC (admin/user) |
| A02 Cryptographic Failures | 비밀번호 해싱(bcrypt/argon2), JWT 서명, 민감 데이터 암호화 |
| A03 Injection | `input_validation.py`로 SQL/XSS/경로 traversal 사전 차단, 모든 입력에 field_validator |
| A04 Insecure Design | 위협 모델링 문서화, 보안 요구사항 명시 |
| A05 Security Misconfiguration | CORS 허용 오리진 제한, 보안 헤더(`X-Content-Type-Options`, `X-Frame-Options`, `HSTS`, `CSP`) |
| A06 Vulnerable Components | `dependency_audit.py`로 pip-audit 정기 실행, 버전 고정 |
| A07 Identification & Auth Failures | JWT/OAuth2 기반 인증, 비밀번호 해싱, 세션 만료 |
| A08 Software & Data Integrity | 모델 파일 해시 검증, 안전한 역직렬화 |
| A09 Logging & Monitoring | 인증 실패/권한 오류 등 보안 이벤트 구조화 로깅 |
| A10 SSRF | 허용 도메인 화이트리스트, 내부 IP 차단 |

---

## 4. 코딩 규칙

### 4.1 Python 스타일

- **Python 3.11** 타겟
- **타입 힌트 필수** — 공개 함수/클래스에 타입 애너테이션 작성
- **docstring 필수** — 모든 공개 함수/클래스에 한글 docstring 작성
- **f-string 사용** — 문자열 포맷팅은 f-string 우선
- **경로 처리** — `pathlib.Path` 사용 (`os.path` 지양)

### 4.2 import 순서 (ruff isort)

```
1. 표준 라이브러리 (sys, os, re, json, etc.)
2. 서드파티 (fastapi, pydantic, torch, etc.)
3. 로컬 모듈 (brain_engine.*, scripts.*, etc.)
```

각 그룹 내 알파벳 순 정렬, 빈 줄로 그룹 구분.

### 4.3 함수/클래스 작성

- 함수 길이: 50줄 이하 권장, 100줄 초과 시 분할 필수
- 클래스 단일 책임 원칙 (SRP) 준수
- 매직 넘버 금지 — 상수로 명시 (`MAX_TEXT_LENGTH = 2000` 등)
- 예외 처리: bare `except` 금지, 특정 예외만 포착

### 4.4 Pydantic 모델

모든 API 요청 모델은 `field_validator`를 사용해 입력 검증 필수:

```python
class NLIRequest(BaseModel):
    premise: str
    hypothesis: str

    @field_validator("premise", "hypothesis")
    @classmethod
    def _validate_nli_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(v, field_name="NLI 텍스트", max_length=MAX_TEXT_LENGTH)
```

### 4.5 인증 적용

`/health`를 제외한 모든 엔드포인트는 `Depends(require_auth)` 또는 `Depends(require_role(ROLE_ADMIN))` 적용 필수.

---

## 5. 테스트 규칙

### 5.1 테스트 프레임워크

- **pytest** 사용 (`pytest==9.2.0`)
- 테스트 파일: `tests/test_*.py` 패턴
- 모든 신규 기능은 테스트 코드와 함께 커밋 필수

### 5.2 테스트 작성 가이드

- 테스트 이름은 `test_<기능>_<시나리오>` 패턴
- FastAPI 엔드포인트 테스트는 `TestClient` 사용 (실제 서버 미가동)
- 인증이 필요한 엔드포인트 테스트는 `auth_headers` 픽스처 사용
- CPU-only 환경에서 실행 가능해야 함 (GPU 의존 테스트 금지)
- 외부 네트워크 호출 금지 (오프라인 환경에서도 실행 가능)

### 5.3 테스트 실행

```bash
# 전체 테스트
python -m pytest tests/ -q

# 특정 테스트 파일
python -m pytest tests/test_input_validation.py -v

# 커버리지 포함
python -m pytest tests/ --cov=brain_engine --cov=api_server
```

### 5.4 최소 커버리지

- 신규 모듈: 테스트 커버리지 90% 이상
- 전체 테스트 스위트: 회귀 없음 (모든 기존 테스트 통과 필수)

---

## 6. 정적 분석 규칙

### 6.1 mypy (타입 체크)

```bash
python -m mypy api_server.py brain_engine/auth.py brain_engine/input_validation.py scripts/*.py
```

- 신규/수정 코드는 mypy 0 오류 통과 필수
- `mypy.ini` 설정 파일 준수
- `ignore_missing_imports = True` (torch 등 타입 스텁 없는 라이브러리)

### 6.2 ruff (린트)

```bash
# 린트 검사
python -m ruff check api_server.py brain_engine/ scripts/ tests/

# 자동 수정
python -m ruff check --fix api_server.py brain_engine/ scripts/ tests/
```

- `ruff.toml` 설정 파일 준수
- `E501` (라인 길이) 규칙은 제외 (프로젝트에서 긴 줄 허용)
- 모든 린트 오류는 커밋 전 수정 필수

---

## 7. 보안 개발 규칙

### 7.1 입력 검증

모든 사용자 입력은 `brain_engine/input_validation.py`의 `validate_text_input()`을 통과해야 함:

- SQL 인젝션 패턴 탐지 및 차단
- XSS 패턴 탐지 및 HTML 이스케이프
- 경로 traversal 패턴 탐지 및 차단
- 최소/최대 길이 검증

### 7.2 인증 및 인가

- API 키 기반 인증 (`X-API-Key` 헤더 또는 `Authorization: Bearer <token>`)
- JWT HS256 토큰 발급/검증 (만료 시간 1시간)
- RBAC: `admin` (모든 엔드포인트), `user` (추론/피드백/협업 엔드포인트)
- `/health`만 인증 면제

### 7.3 시크릿 관리

- 평문 비밀번호/API 키 하드코딩 금지
- `scripts/secret_scan.py`로 커밋 전 시크릿 스캔 필수
- 테스트 데이터에도 평문 시크릿 사용 금지 (해시된 값만 사용)

---

## 8. 커밋 및 PR 규칙

### 8.1 커밋 메시지 형식

```
[우선순위 N] <작업 내용 요약>

- 세부 변경사항 1
- 세부 변경사항 2
- 테스트 결과: X passed
```

예시:
```
[우선순위 7] 린트(ruff) 적용

- ruff.toml 린트 설정 파일 추가
- requirements.txt에 ruff==0.17.6 추가
- 전체 테스트 555개 통과 (회귀 없음)
```

### 8.2 커밋 전 체크리스트

- [ ] 모든 테스트 통과 (`python -m pytest tests/ -q`)
- [ ] mypy 타입 체크 통과 (신규/수정 파일)
- [ ] ruff 린트 통과 (`python -m ruff check --fix`)
- [ ] 시크릿 스캔 통과 (`python scripts/secret_scan.py .` — 대상 디렉토리만)
- [ ] 관련 문서 업데이트 (필요 시)

### 8.3 브랜치 규칙

- 현재 브랜치: `arena/b72e98e3-ghidra`
- 다른 브랜치 생성/푸시 금지 (Arena 세션 추적용)
- 푸시 전 `git status`로 작업 파일만 스테이징되었는지 확인 (vault, data, state 파일 제외)

---

## 9. 문서화 규칙

### 9.1 필수 문서

- `AGENTS.md` — 이 파일 (AI 에이전트 작업 규칙)
- `CLAUDE.md` — Claude 코드용 간결 참조
- `model_card_efficient_model.md` — 모델 카드 (구조, 파라미터, 성능)
- `data_quality_report.md` — 데이터 품질 보고서
- `owasp_audit_report.json` — OWASP 감사 보고서

### 9.2 문서 업데이트 시점

- 신규 모듈 추가 시: 해당 모듈 설명 추가
- 보안 설정 변경 시: `owasp_audit_report.json` 재생성
- 모델 구조 변경 시: `model_card_efficient_model.md` 업데이트
- API 엔드포인트 추가/변경 시: `api_server.py` docstring + 테스트

---

## 10. 디버깅 및 문제 해결

### 10.1 일반적인 문제

| 문제 | 원인 | 해결 방안 |
|------|------|----------|
| `ImportError: brain_engine` | sys.path 미설정 | `sys.path.insert(0, str(Path(__file__).resolve().parent))` 추가 |
| `InputValidationError` | SQL/XSS/경로 traversal 패턴 탐지 | 입력 텍스트에서 위험 패턴 제거 후 재요청 |
| `AuthenticationError` | 토큰 만료/위조 | 새 토큰 발급 또는 `auth_store.issue_token()` 재호출 |
| OOM (exit 137) | 배치 크기 과대 | 배치 크기 축소 (64→32→16) |
| mypy 오류 | 타입 애너테이션 누락 | `dict[str, Any]` 등 명시적 타입 파라미터 추가 |

### 10.2 로그 확인

- 보안 이벤트: `logging` 모듈 사용, `logger.warning()` 이상 수준
- 테스트 실패: `pytest -v`로 상세 출력 확인
- 서버 시작 실패: `python api_server.py` 직접 실행으로 에러 메시지 확인

---

## 11. Phase 4 진행 현황 (참고)

| 우선순위 | 항목 | 상태 |
|---------|------|------|
| 1 | 입력값 검증(SQL/XSS) | ✅ 완료 |
| 2 | 패키지 취약점(pip-audit) | ✅ 완료 |
| 3 | 보안 스캔(gitleaks→secret_scan.py) | ✅ 완료 |
| 4 | OWASP Top 10 감사 | ✅ 완료 |
| 5 | 인증·인가 | ✅ 완료 |
| 6 | 타입 체크(mypy) | ✅ 완료 |
| 7 | 린트(ruff) | ✅ 완료 |
| 8 | 프로젝트 규칙 파일(이 문서) | ✅ 작성 중 |
| 9 | 라벨 오류 탐지(cleanlab) | ✅ 완료 |
| 10 | 데이터 누수 검증 | ✅ 완료 |
| 11 | 대표성·편향 | ✅ 완료 |
| 12 | Baseline 비교 | ✅ 완료 |
| 13 | 슬라이스 평가 | ✅ 완료 |

---

## 12. Phase 5: 양자화 두뇌(.sbrain) 완성 및 추론 API 통합

| 우선순위 | 항목 | 상태 |
|---------|------|------|
| 1 | 문서 정비: AGENTS.md/CLAUDE.md Phase 4 현황 업데이트 | ✅ 완료 |
| 2 | .sbrain 포맷 표준화 | ✅ 완료 |
| 3 | quantized 모델 → .sbrain 변환 파이프라인 | 🔄 진행 중 |
| 4 | .sbrain 기반 추론 엔진 통합 | ⏳ 대기 |
| 5 | API 서버에 .sbrain 추론 엔드포인트 추가 | ⏳ 대기 |
| 6 | Wiki 지식베이스 연동 | ⏳ 대기 |
| 7 | 온라인 학습 + 피드백 루프 완성 | ⏳ 대기 |
| 8 | 다언어(ko/en/zh/ja/ru) 다중 태스크 검증 | ⏳ 대기 |
| 9 | 최종 통합 테스트 및 성능 벤치마크 | ⏳ 대기 |
| 10 | 배포 패키지화 (외장하드 실행 가능 형태) | ⏳ 대기 |

**최종 업데이트**: 2026-12-08
**작성자**: AI 에이전트 (Arena.ai Agent Mode)
**브랜치**: `arena/b72e98e3-ghidra`
