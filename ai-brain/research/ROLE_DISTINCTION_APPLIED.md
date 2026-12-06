# 직접 적힌 대상 ≠ 다른 절에서 추론한 목표: 구현·적용 기록

사용자 요구에 따라 단지 파일에 '구별'이라고 적는 것을 넘어서, `brain_engine/role_claim_pipeline.py`의 **서로 다른 필드**와 `tools/apply_role_claim_ledger.py`의 **수신 답안 적용 경로**를 만들었다. 원문과 출처별 응답을 보존한 `role_span_review/CLAIM_LEDGER_THREE_SENTENCES.json` 3문장×2답안에 실행했다.

- S1 지도 문장: 두 답안 모두 `여행자의 길 찾기에`를 도움 표현과 **같은 절에 있는 대상 후보**로 남김. 상태 `eligible_as_direct_argument`는 **절 위치 요건만** 만족한다는 뜻; 의미 인증 아님.
- S2 안내문/인용 문장: 두 답안의 `도서관의 안내문을`을 같은 절 후보로 남김. 현 수동 절 범위는 인용 구조를 따로 분리하지 **못하므로** `eligible`을 인용 관계 또는 사실 발생의 확인으로 해석하면 안 된다. 기존 별도 상태 `quoted_help_not_asserted`는 원본 장부에 보존.
- S3 조건 문장: 답안 A `direct_argument=None`, `inferred_goal=None` (A의 F에는 다리 완성 가능성을 논의했다는 메모 유지); B `direct_argument=None`, `inferred_goal=마을의 다리는`, 상태 `inference_requires_evidence`. 서로 다른 답은 `disagreement_retained=True`. 결과절 표현을 직접 목적어 필드에 잘못 넣는 개발 반례는 `not_direct_argument_of_help`가 된다.

처음 실행 시 이견 집계에 generator를 `len()`으로 세려다 TypeError 발생. 두 필드의 **튜플을 담은 집합**으로 수정해 실제 3문장 적용 및 3개 단위 검사 통과. **후속 갱신:** 최초 실행에서는 절 경계를 개발자가 수동 지정했다. 이제 `automatic_help_scope.py`가 문장 ID를 보지 않고 세 문장의 좁은 표면 형태에서 술어와 절/문장 상태를 제안하며, 적용 도구가 그 출력을 받아 3문장 전체에 재실행한다. 인용문의 `없었다`는 말한 사람의 부정으로 남기고 도움 자체의 부정으로 옮기지 않는다. 조건문 #3의 뒤 절 목표는 여전히 `inference_requires_evidence`. 복잡한 부정·인용·대비 절은 보류한다. 개발용 5검사 PASS. **이 역시 정해진 형태의 파서일 뿐 한국어 전체를 이해하는 모델이 아니다.** 입력 기록의 역할 필드 배치는 답변을 본 뒤 분석자가 정리한 것이다. 따라서 이 함수는 한국어를 자동 이해하거나 눈가림 정답을 만드는 것이 아니다. `gold_certified=False`, `automatic_entailment_verified=False`; 제품 및 언어 모델 훈련 경로 미연결. 3번의 외부 답안 이견을 없애지 않고 보존했다.

**다음 평가 계약:** 새 문제부터 명시적 직접 논항, 타 절에서 추론한 목표, 실제 수혜자, 부정·조건/인용, 전체 표현과 중심 단어를 *위임 전에* 각각 정의하고 수신한다. 이 구조가 모델 성능을 높였는지는 새 합법 미노출 집합의 역할·종류·상태·보류율 비교 전에는 말하지 않는다.
