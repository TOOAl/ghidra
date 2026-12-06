name: AI Brain Gates

# 🧠 ai-brain 게이트를 **자동으로** 돌리는 워크플로.
#
# WHY THIS EXISTS
#   v7.3.8 감사에서 이상한 일을 확인했어요: 게이트 6개가 전부 그린인 상태인데도
#   그 안에서 침묵 오답 2건이 살아 있었어요. 원인은 두 가지였죠 —
#     (a) 게이트가 기능("이 함수가 맞게 craft 되는가")만 묻고 구조는 안 물었다
#         → tools/test_audit_structural.py (불변식 게이트) 신설로 해결
#     (b) 게이트가 **아예 자동으로 돌지 않았다** (수동 실행뿐)
#         → 이 워크플로로 해결
#   자동으로 돌지 않는 게이트는 "어제 누군가 돌렸을 때 그린"이었을 뿐이에요.
#
#   build-ghidra.yml 은 push 시 ai-brain/** 만 바뀐 경우 10분짜리 C++/Java 빌드를
#   건너뛰어요. 그래서 두뇌 코드만 바뀐 PR 은 지금까지 **아무 검증도 없이** 병합될 수
#   있었죠. 이 워크플로가 그 구멍을 막아요(전체 ~20초).
#
# 여기서 돌리지 않는 것 (정직 고지)
#   verify_gather_flags.py · verify_ghidra_facts.py 는 **live Ghidra dist + gcc** 가
#   필요해요(러너에 dist 를 배달하는 건 이 워크플로의 목적과 안 맞아요).
#   로컬에서 `bash ai-brain/tools/fetch_ghidra_dist.sh` 후 jdkenv 파이썬으로
#   실행해요. 두 도구 모두 선행조건이 없으면 추측하지 않고 rc=3 으로 정직 skip 해요.

on:
  push:
    paths:
      - 'ai-brain/**'
      - '.github/workflows/ai-brain-gates.yml'
  pull_request:
    paths:
      - 'ai-brain/**'
      - '.github/workflows/ai-brain-gates.yml'

jobs:
  gates:
    # ubuntu-24.04 로 고정 — build-ghidra.yml 과 같은 이유(재현 가능한 glibc).
    runs-on: ubuntu-24.04
    defaults:
      run:
        working-directory: ai-brain
    steps:
      - name: Checkout repository
        uses: actions/checkout@v6

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          # vendor 휠(cp311)·jdkenv 와 같은 계열로 맞춰요
          python-version: '3.11'

      - name: Compile all brain sources
        run: |
          python -m compileall -q brain_engine tools launch_brain.py

      # 각 게이트를 **따로** 스텝으로 두어요 — 어느 게이트가 깨졌는지 로그를
      # 뒤지지 않아도 바로 보이게.
      - name: Gate — structural audit invariants
        run: python tools/test_audit_structural.py

      - name: Gate — N4 muldiv (oracle vs gcc native ground truth)
        run: python tools/test_n4_muldiv.py

      - name: Gate — N3 control flow + memory craft
        run: python tools/test_n3_craft.py

      - name: Gate — N3 SLM online synthesis + hallucination defence
        run: python tools/test_n3_slm_online.py

      - name: Gate — quest resilience
        run: python tools/test_quest_resilience.py

      - name: Gate — Windows offline bootstrap
        run: python tools/verify_windows_bootstrap.py

      - name: Gate — brain self audit (4 criteria)
        run: python tools/audit_brain.py

      # 메타 게이트 — **위에 있는 게이트 전부**의 자기효능 검증이에요. 원래 결함 38종을
      # 되살렸을 때 해당 게이트가 정말로 빨개지는지(그리고 *기대한 그 검사*로 빨개지는지)
      # 매 실행마다 측정해요. 게이트를 약화시키면 여기서 드러나요.
      # 스스로 베이스라인(변이 없음)을 먼저 요구하므로 뒤에 두어요. 파일을 변이시킨 뒤
      # sha256 로 원본 복원을 검증하고, 마지막에 게이트 전부를 다시 돌려 트리를 증명해요.
      # live Ghidra 가 필요한 verify_* 2종은 rc=3 정직 skip 이라 대상에서 제외(미측정).
      - name: Gate — numeric learning and human-review safeguards
        run: |
          python tools/test_learning_lab.py
          python tools/test_learning_followup.py
          python tools/test_bilingual_context.py
          python tools/test_context_revision.py
          python tools/test_context_audit.py
          python tools/test_context_instructions.py
          python tools/test_context_revision_r2.py
          python tools/test_local_model_pilot.py
          python tools/test_save_outcome_probe.py
          python tools/test_save_lifecycle_probe.py
          python tools/test_atomic_save_probe.py
          python tools/test_save_policy_probe.py
          python tools/test_response_contract.py
          python tools/test_claim_evidence.py
          python tools/test_save_restore_probe.py
          python tools/test_host_observation.py
          python tools/test_runtime_discovery_contract.py
          python tools/test_runtime_profile.py
          python tools/test_startup_contract.py
          python tools/test_environment_plan.py
          python tools/test_runtime_validation.py
          python tools/test_cognitive_cycle.py
          python tools/test_conditional_judgment.py
          python tools/test_availability_reasoning.py
          python tools/test_availability_language.py
          python tools/test_availability_guard.py
          python tools/test_understanding_probe.py
          python tools/test_availability_interpretation.py
          python tools/test_availability_context.py
          python tools/test_availability_plan.py
          python tools/test_meeting_request.py
          python tools/test_meeting_evidence_binding.py
          python tools/test_meeting_wording_review.py
          python tools/test_meeting_semantics.py
          python tools/test_meeting_understanding_review.py
          python tools/test_meeting_explanation.py
          python tools/test_meeting_participants.py
          python tools/test_meeting_clarification.py
          python tools/test_meeting_dialogue_review.py
          python tools/test_dialogue_result_language.py
          python tools/test_bidirectional_probe.py
          python tools/test_learned_condition_probe.py
          python tools/compare_meeting_explanations.py
          python tools/test_judgment_plan_link.py
          python tools/test_delegation_identity.py
          python tools/test_grounded_review.py
          python tools/test_email_task_interpreter.py

      - name: Gate — evaluation provenance and resource reporting
        run: python tools/test_evaluation_readiness.py

      - name: Gate — automatic evidence monitoring
        run: |
          python tools/test_evidence_monitor.py
          python tools/test_evidence_mutations.py

      - name: Gate — runtime receipts and conflicts
        run: python tools/test_runtime_audit.py

      - name: Gate — portability
        run: |
          python tools/test_portability.py
          python tools/brain_portability.py

      - name: Gate — mutation suite (do the gates still catch the defects)
        run: python tools/test_mutation_suite.py

- `CONDITION_BENCHMARK.md`: 11규칙×8분할 실제학습비교. 추가관측후수치성능저하/가설공간밖잘못된확정공개. 언어성장아님.

- `RULE_SPACE_REVIEW.md`: 동일관측에서8/18/256규칙공간비교. 오답감소와보류증가, 회고평가·식별한계구분. 언어능력향상아님.

- `CSAT_EXTERNAL_BASELINE.md`: 공식출처목록/권리미결/지문분리·형별채점준비. 실제기출0/모델응답0/성적미측정.

- `CSAT_REVIEW_BATCH_01.md`: 국어1~3/영어18~24 의미검토초안. 선택일치와 해설검증 구별, 자동학습아님.

- `CSAT_SUPPLEMENT_COMPARISON.md`: 추가 문제·해설5개 수신/기존10초안대조. 해설표현의조건·양상주의와과목혼입연결위험 기록.

- `CSAT_REVIEW_BATCH_02.md`: 국어4~9 원문·해설대조 초안. 계약별당사자/특정권리포기/무효주장/생략조건 구별, 모델학습아님.

- `CSAT_REVIEW_BATCH_03.md`: 국어10~13/영어25~28 원문·해설·도표 대조. 접촉정지와자유최대이동의조건미확인 분리. 모델학습아님.

- `TEXT_WEIGHT_PILOT.md`: 직접구현한문자임베딩MLP의실제가중치400회학습·저장재개. 수능이해/운영코어통합아님.

- `TEXT_CONTINUATION.md`: 같은문자모델에서추가학습3방식실행. 새/이전분포손실과UNK영향,망각발생·해결단정금지.

- `ROLE_TEXT_WEIGHT_PILOT.md`: 문자기록-주장역할일치실제학습. 2방식모두50%로실패,가중치변화와관계이해구분.

- `ROLE_DIAGNOSTICS.md`: 표현충돌상한/첫8개맞춤/SGD·Adam비교 실제실행. 두표현의실패원인구별,관계학습미성공유지.

- `ROLE_INTERACTIONS.md`: 일반벡터곱구조18회학습비교. 첫8개맞춤한번성공/전체학습미성공/선택적보고금지.

- `ROLE_SCALING.md`: 자료8/32/168개·3시드 학습경과와오답출력확률 진단. 보류비용·과신·불안정성보존.

- `ROLE_PAIR_LEARNING.md`: 쌍배치/순위손실9학습비교. 현재형식성적상승과의미보존필드순서변경실패를함께보존.

- `ROLE_INVARIANCE.md`: 순서·공백다양화9학습비교. 순서변경개선/미학습무공백퇴보/새이름제한평가 함께보존.

- `ROLE_SENSITIVITY.md`: 나열순서유지/값교환반응/근거없음·출력점수 분리. 공백삭제충돌과미확인출력부재 기록. 추가학습없음.

- `ROLE_EVIDENCE.md`: 3상태출력6학습비교. 빈기록과누락/다른사건unknown 구분,원문자열중복회계와남은부분기록오류.

- `MULTI_EVIDENCE.md`: 4상태3학습과명시스키마검증병행. 충돌점수상승/중복오판/이전능력퇴보/규칙기정답대체경계 보존.

- `MULTI_EVIDENCE_TUNING.md`: 중복집중×복습12추가학습. 두실패동시해결미성공과정확표현충돌없음 진단.

- `RECORD_SET_PILOT.md`: 기록별공유문자표현·min/max집계6학습비교. 중복개선과충돌누락/기존능력차이를함께기록.

- `RECORD_CONFLICT.md`: 어려운충돌집중6추가학습. 충돌평균개선없음,한역할변경/사건ID교환약점기록.

- `RECORD_AUGMENTATION.md`: 사건ID×한역할변형12추가학습. 국소개선과결합시큰회귀/결합진단실패보존.

- `RECORD_REPRESENTATION.md`: 15모델정확충돌0진단과출력층/전체6학습. 부모부터학습100%,개발격차/CE악화보존.

- `RECORD_PAIR_SPLIT.md`: 이름쌍분리·공유키양쪽제거·무작위초기6학습. 중복/충돌상충과쌍별격차보존.

- `RECORD_RESOLUTION.md`: 8/16구간6학습(8구간은이전실행정확재현),충돌개선/단일근거퇴보와용량혼입기록.

- `RECORD_SINGLE_FOCUS.md`: 단일근거과잉충돌3→34/240진단과집중6추가학습,부모대비회복없음.

- `RECORD_CENTER_SPREAD.md`: 동일정보/동일파라미터/초기함수동등좌표6학습,대조대비소폭차이와부모대비악화보존.

- `RECORD_AUXILIARY.md`: 개별기록보조지도6학습. 과잉충돌0이지만반박→지지증가와전체회귀,실패보존.

- `AUXILIARY_LEARNING_LITERATURE.md`: 관련5논문읽기범위/검증가설,9저장모델그라디언트무학습진단과과도한인과해석제한.

- `RECORD_TASK_HEADS.md`: 공유/분리/보조기울기차단9학습. 차단의회복은보조지식통합아님을명시,학습중그라디언트로그보존.

- `MATHEMATICAL_CORE_CANDIDATES.md`: 네증거상태·역할결합·대칭·집합표현문헌검토,코드연결/적용금지조건/실험우선순위. 새학습0.

- `WEIGHT_MATHEMATICS_AND_EVIDENCE_AXES.md`: 가중치갱신문헌/Adam수식검사와4CE·비트보조·2축9실제학습. 두축조건회귀/false support증가보존.

- `RECORD_PROJECTED_AUX.md`: 분리헤드에서 평균/차단/비대칭보조투영 9학습. raw내적조건충족에도 개발회귀, 운영미채택.

- `LANGUAGE_UNDERSTANDING_PRIORITY.md`: 일반 언어 이해 우선 원칙과 전이/회귀 확인 기준.
- `LANGUAGE_FOUNDATION_FEASIBILITY.md`: 로컬 자원·공식 저장소·가중치 접근 제약 점검 및 국어1번 출처 재대조. 새 언어 학습으로 계수하지 않음.

- `UNDERSTANDING_RESOURCE_INDEPENDENCE.md`: 이해 원리·외부 방법 학습 문헌의 근거/한계와 자원 독립성 검증 계약. 연구 가설이며 새 학습 아님.

- `COMPOSITIONAL_LEARNING_METHOD_REVIEW.md`: Nature MLC 방법 일부와 비판 논문 대조. 기호 재명명/새 연산조합/새 규칙족을 분리하는 학습 전 관문; 재현/학습 미실행.

- `COMPOSITIONAL_AUDIT_RESULTS.md`: 유한8문법의 예시 충분성/질의 식별성과 표면·연산족 중복 감사 시연. 7검사 통과, 학습 아님.

- `COMPOSITIONAL_STUDENT_RESULTS.md`: 27684파라미터 학생6실제학습. 학습입력100%/새질의구조0%, 대응다양화와조합전이구별.

- `HUMAN_COMPUTER_COMPOSITION_DIAGNOSTIC.md`: 동결6모델 재생과족별길이검사. 같은족·같은길이보류0개라는설계공백발견, 인간/컴퓨터강점의역할구분.

- `COMPOSITIONAL_LENGTH_CONTROL_RESULTS.md`: 같은족·길이 보강6실제학습, 정답중복/비중복 분리에도 새구조0%.

- `GEMMA_SOURCE_COMPONENT_REVIEW.md`: 공식Apache2.0추론코드의부품검토와독립attention수식4검사. 가중치확보/모델재현/학습아님.

- `SHARED_CONTEXT_STUDENT_RESULTS.md`: 동용량13924파라미터 공유토큰 local/평균문맥6학습, 새구조전이0%와학습미적합동시기록.

- `SHARED_LOCAL_EXPRESSIVITY_AUDIT.md`: shared_local의위치별가산logit한계:6사례반례/정확유리수증명서2개. mean_context에는적용하지않음.

- `INTERACTION_STUDENT_RESULTS.md`: 같은22564파라미터의affine/tanh출력비교. 반례게이트2+전체6실제학습, nonlinear학습100%에도새구조0%.

- `SCOPE_ENCODING_RESULTS.md`: prefix/tree구문좌표6학습. 정보보존좌표변경,새정답조합0%/중복출력집단만일부향상.

- `QUESTION_CONDITIONED_CORE_STUDY.md`: 실제영어18번에서질문에따른핵심·배경·조건구분. 한지문/기출1+진단3초안,미학습/의미미승인.

- `QUESTION_FOCUS_LEARNING_RESULTS.md`: 새로작성한합성한국어24글의질문조건부근거선택6학습. 개발64.58%이나글단위4문항모두정답4.17%,외부일반화미검증.

- `QUESTION_FOCUS_ABSTENTION_RESULTS.md`: 합성한국어근거유무짝6학습, mixed개발전체보류로실패. 질문표현만바꾸는진단별도보존.

- `QUESTION_PARAPHRASE_RESULTS.md`: 질문다양화6실행(3정확재현+3새조건). 기존개발일부회복22.92%이나새질문에서는전체보류,미채택.

- `QUESTION_INTENT_AUX_RESULTS.md`: 학습전용의도보조6실행(3재현+3새조건),새4문구분류91.67%에도근거선택0%와전체보류유지.

- `INTENT_INTERFACE_RESULTS.md`: 의도분류3+주선택6학습. 고정분류기공유대조에서soft학습interface의새표현정답20.83%/과잉보류79.17%,제한회복·미채택.
