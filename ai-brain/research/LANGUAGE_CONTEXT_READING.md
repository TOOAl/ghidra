# 시간·조건·비유·지시·예외: 읽을 자료와 평가 설계 연결

확인 기준: 2026-11-08. 공식 학회 페이지·초록·검색 발췌 및 공개 교재 절 소개를 확인한 1차 선별이다.
전문·보충자료 완독, 독립 재현, 권리 검토 완료를 뜻하지 않는다. 자료를 학습에 수입하지 않았다.
아래 설계 제안은 우리의 제안이며, 해당 논문이 우리 평가 체계나 모델 성능을 검증했다는 뜻이 아니다.

## 논문

1. **시간** — Chu et al. (ACL 2024), *TimeBench: A Comprehensive Evaluation of Temporal Reasoning Abilities in Large Language Models*.
   https://aclanthology.org/2024.acl-long.66.pdf
   계층적인 시간 추론 평가를 제시한다. 우리에게는 시점·기간·사건 순서와 사실의 시간적 변화를 나누어 평가하는 출발점이다.
   같은 이름의 다른 TIMEBench와 혼동하지 않는다.
2. **생략된 조건/모호성** — Min et al. (EMNLP 2020), *AmbigQA: Answering Ambiguous Open-domain Questions*.
   https://aclanthology.org/2020.emnlp-main.466/
   가능한 답들과 질문의 명확화된 재서술을 다룬다. 모든 생략이나 대화 확인 질문을 해결한 연구는 아니다.
   우리 제안: 모호한 해석을 하나로 몰래 확정하지 말고 해석 후보와 확인 질문을 기록한다.
3. **비유** — Chakrabarty et al. (EMNLP 2022), *FLUTE: Figurative Language Understanding through Textual Explanations*.
   https://aclanthology.org/2022.emnlp-main.481/
   비꼼·직유·은유·관용구의 추론과 설명을 다룬다. GPT-3와 사람의 협업으로 구축한 자료이므로 순수 사람 작성 데이터로 표시하면 안 된다.
   우리 제안: 정답 라벨과 별도로 비유 해석의 설명을 검토한다. 영어 결과를 한국어에 그대로 일반화하지 않는다.
4. **지시 대상/편향** — Rudinger et al. (NAACL 2018), *Gender Bias in Coreference Resolution*.
   https://aclanthology.org/N18-2002/
   대명사 성별만 다른 최소 쌍으로 공지시 해석 편향을 평가한다. 모든 지시 표현의 포괄적 이론은 아니다.
   우리 제안: 근거 없는 인물 추정과 성별 고정관념을 분리해서 검사한다.
5. **예외와 추론 수정** — Rudinger et al. (Findings EMNLP 2020), *Thinking Like a Skeptic: Defeasible Inference in Natural Language*.
   https://aclanthology.org/2020.findings-emnlp.418/
   새 증거가 기존 추론을 강화하거나 약화하는 경우를 다룬다.
   우리 제안: 최초 판단 뒤 예외 정보를 주고 판단을 적절히 수정하는지, 예외를 과잉 일반화하지 않는지 검사한다.
6. **최근 후보: 비유** — Findings EMNLP 2025, FLUTE.st 관련 논문.
   https://aclanthology.org/2025.findings-emnlp.942.pdf
   발췌에서 비유의 근원/목표 영역 주석과 NLI 분석을 확인했다. 서지·전문과 데이터 권리는 추가 검토 전이며 채택하지 않았다.
7. **최근 후보: 시간적 맥락** — Das (Findings ACL 2026), *TIME: Temporally Intelligent Meta-reasoning Engine for Context-Triggered Explicit Reasoning*.
   https://aclanthology.org/2026.findings-acl.1936/
   대화의 시간 단서와 맥락 변화에 따른 추론 제어를 다룬다. 2024 TimeBench와는 다른 연구/진단 평가다.
   저자 보고 효과는 우리 독립 재현 결과가 아니다. 학습 중 퇴화도 PDF 발췌에 보고되어 있어 검증 전 채택하지 않는다.

## 대학 입문 공개 교재

**Essentials of Linguistics, 2nd Edition**, Chapter 8: Pragmatics.
- 8.4 Conversational implicatures: 함축 관련 절(목차 확인).
- 8.8 More about the Cooperative Principle:
  https://ecampusontario.pressbooks.pub/essentialsoflinguistics2/chapter/8-8-more-about-the-cooperative-principle/
- 8.14 Analysing meaning dynamically:
  https://ecampusontario.pressbooks.pub/essentialsoflinguistics2/chapter/8-14-analysing-meaning-dynamically/
  대화의 공통 기반이 갱신되는 분석을 소개한다.
- 주의: 교재 판본을 구분한다. 도서 소개의 오래된 리뷰와 현 2판 목차는 범위가 다를 수 있다.

**Essentials of Linguistics Remix 2.0**, Canada College, Chapter 6: Meaning — Semantics and Pragmatics.
https://socialsci.libretexts.org/Courses/Canada_College/Essentials_of_Linguistics_Remix_2.0/06:_Meaning-_Semantics_and_Pragmatics
- 6.7: entailments vs. implicatures.
- 6.12: deixis — 나/여기/오늘처럼 발화 상황에 따라 해석되는 표현.
이는 공개 대학 수준 교재 후보이며 한국 학교의 특정 검정 교과서 채택·성취기준을 확인한 것은 아니다.

## 현재 평가를 바로 승인할 수 없는 이유와 개선 제안

- 기존 4분류는 작업용 초안이다. 논문의 공식 공통 분류 체계가 아니다.
- compatible은 '같이 참일 수 있음', entailment는 '전제가 참이면 결론도 따라옴'으로 구분해야 한다.
  서로 관련 없는 문장도 양립 가능하므로, 비유/문맥 부족과 경계가 겹칠 수 있다.
- needs_context는 진릿값 관계 자체보다 판단 가능성에 대한 상태다. context_difference 역시 양립성과 겹친다.
- 따라서 사람 검토에서 **관계(함의/충돌/중립), 정보 충분성, 맥락 차이, 확인 질문**을 별도 축으로 나누는 안을 검토한다.
  지금 정답을 자동 변경하거나 새 분류를 검증 완료로 선언하지 않는다.
- H05의 비유는 관습적 해석이면 머리카락 색과 양립할 수 있고, 의도 확인 과제라면 보류가 합리적이다.
  무엇을 평가할지 명시한 뒤 사람에게 재검토받는다. needs_context 하나만 유일 정답이라고 강제하지 않는다.
- H04의 '어제', H07의 '그/오늘'은 같은 대화·발화자를 전제하는지에 따라 달라진다.
  발화자·시점·시간대·대화 ID를 명시한 최소 쌍을 제안한다.

권리: 공개 열람과 데이터/교재의 학습·재배포 허가는 별도다. 각 라이선스와 생성 데이터의 유래를 검토하기 전에는 학습 교재로 수입하지 않는다.
다음 단계: 기초 교재 개념 → 논문 평가 설계 → 한국어 최소 쌍 초안 → 사람 검토 → 새 고정 평가.
