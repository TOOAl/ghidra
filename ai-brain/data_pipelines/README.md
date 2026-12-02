# 이중 데이터 파이프라인 (Dual Data Pipeline)

인간의 언어 학습과 컴퓨터의 언어 학습을 위한 **완전히 분리된 두 개의 데이터 파이프라인**을 구축합니다.

## 디렉토리 구조

```
data_pipelines/
├── human_language/           # 인간 언어 학습 데이터
│   ├── sources/              # 원천 데이터 (국가 시험, 교과서, 커리큘럼)
│   │   ├── korea/            # 한국어 (TOPIK 등)
│   │   ├── usa/              # 영어 (SAT, TOEFL 등)
│   │   ├── china/            # 중국어 (HSK 등)
│   │   ├── japan/            # 일본어 (JLPT 등)
│   │   └── russia/           # 러시아어 (TORFL 등)
│   ├── processed/            # 정제된 학습 데이터
│   │   ├── curriculum/       # 교육 기관 커리큘럼
│   │   ├── textbooks/        # 교과서 기반
│   │   └── exams/            # 시험 문제 및 정답
│   └── samples/              # 샘플 데이터
├── computer_language/        # 컴퓨터 언어 학습 데이터
│   ├── sources/              # 원천 데이터 (논문, 학술지, 연구)
│   │   ├── arxiv/            # arXiv 논문
│   │   ├── journals/         # 학술지 (ACL, EMNLP, NAACL 등)
│   │   └── universities/     # 최고 대학 연구 (MIT, Stanford, CMU 등)
│   ├── processed/            # 정제된 연구 데이터
│   │   ├── papers/           # 논문 요약 및 핵심 내용
│   │   ├── experiments/      # 실험 결과 및 재현 코드
│   │   └── benchmarks/       # 벤치마크 데이터
│   └── samples/              # 샘플 데이터
├── shared/                   # 공유 유틸리티
│   ├── collectors/           # 데이터 수집기
│   ├── processors/           # 데이터 정제기
│   └── validators/           # 데이터 검증기
├── schemas/                  # 데이터 스키마 정의
│   ├── human_language_schema.py
│   └── computer_language_schema.py
└── run_pipeline.py           # 파이프라인 실행 스크립트
```

## 파이프라인 분리 원칙

| 항목 | 인간 언어 파이프라인 | 컴퓨터 언어 파이프라인 |
|------|---------------------|---------------------|
| **데이터 소스** | 국가 공인 언어 시험, 교육 기관 커리큘럼, 교과서 | 학술 논문, 학술지, 최고 대학 연구 |
| **저장 경로** | `human_language/` | `computer_language/` |
| **수집기** | `CertificationExamCollector` | `AcademicPaperCollector` |
| **스키마** | `human_language_schema.py` | `computer_language_schema.py` |
| **학습 목적** | 언어 이해, 변수 바인딩, 문법 패턴 | 최신 연구 동향, 모델 아키텍처, 압축 기법 |

두 파이프라인은 **서로 영향을 주지 않으며 독립적으로 수집, 정제, 검증, 학습**됩니다.

## 실행 방법

### 1. 인간 언어: 국가 공인 언어 시험 데이터 수집

```bash
# 샘플 데이터로 테스트
python ai-brain/data_pipelines/run_pipeline.py human exam \
  --language ko \
  --exam TOPIK \
  --level 2 \
  --year 2024 \
  --raw-file ai-brain/data_pipelines/human_language/samples/topik_sample.json
```

지원하는 시험 목록 조회:

```bash
python ai-brain/data_pipelines/run_pipeline.py list-exams
```

### 2. 컴퓨터 언어: 학술 논문 데이터 수집

```bash
# 샘플 데이터로 테스트
python ai-brain/data_pipelines/run_pipeline.py computer paper \
  --title "Attention Is All You Need" \
  --authors "Ashish Vaswani,Noam Shazeer,Niki Parmar" \
  --venue NeurIPS \
  --year 2017 \
  --url https://arxiv.org/abs/1706.03762 \
  --raw-file ai-brain/data_pipelines/computer_language/samples/paper_sample.json \
  --relevance-score 0.95
```

지원하는 학술지 및 대학 목록 조회:

```bash
python ai-brain/data_pipelines/run_pipeline.py list-venues
```

### 3. 파이프라인 통계 조회

```bash
python ai-brain/data_pipelines/run_pipeline.py stats
```

## 데이터 수집 워크플로우

### 인간 언어 파이프라인

```
1. 국가 공인 언어 시험 문제 수집 (사용자 직접)
   - TOPIK (한국어), SAT/TOEFL (영어), HSK (중국어), JLPT (일본어), TORFL (러시아어)
   
2. 원시 데이터를 JSON 형식으로 저장
   - 필수 필드: text, variable_type, expected_answer, explanation, tags

3. 파이프라인으로 수집 및 검증
   - run_pipeline.py human exam --raw-file <파일경로>

4. 정제된 데이터는 human_language/processed/에 저장
```

### 컴퓨터 언어 파이프라인

```
1. 학술 논문 메타데이터 수집 (사용자 직접)
   - arXiv, ACL, EMNLP, NeurIPS, ICML, ICLR 등
   - MIT, Stanford, CMU, KAIST, SNU 등 최고 대학 연구

2. 원시 데이터를 JSON 형식으로 저장
   - 필수 필드: title, abstract, key_findings, methodology, tags

3. 파이프라인으로 수집 및 검증
   - run_pipeline.py computer paper --raw-file <파일경로>

4. 정제된 데이터는 computer_language/processed/에 저장
```

## 데이터 스키마

### 인간 언어 항목 (HumanLanguageItem)

| 필드 | 타입 | 필수 | 설명 |
|------|------|------|------|
| item_id | str | O | 고유 ID |
| source_id | str | O | 소스 메타데이터 참조 |
| language | str | O | ko, en, zh, ja, ru |
| text | str | O | 원문 |
| difficulty_level | str | O | 난이도 |
| variable_type | str | X | 시간, 장소, 행위자, 목적, 수단, 조건, 결과 |
| expected_answer | str | X | 정답 (시험 문제인 경우) |
| explanation | str | X | 해설 |
| tags | list[str] | X | 태그 목록 |

### 컴퓨터 언어 항목 (ComputerLanguageItem)

| 필드 | 타입 | 필수 | 설명 |
|------|------|------|------|
| item_id | str | O | 고유 ID |
| source_id | str | O | 소스 메타데이터 참조 |
| title | str | O | 논문 제목 |
| abstract | str | O | 초록 |
| full_text_path | str | X | 원문 파일 경로 |
| key_findings | list[str] | X | 핵심 발견사항 |
| methodology | str | X | 방법론 |
| datasets_used | list[str] | X | 사용 데이터셋 |
| metrics | dict | X | 평가 지표 |
| code_available | bool | X | 코드 공개 여부 |
| code_url | str | X | 코드 URL |
| tags | list[str] | X | 태그 목록 |
| relevance_score | float | X | 우리 프로젝트 관련성 (0-1) |

## 다음 단계 (계획)

1. **인간 언어**: 국가 공인 시험 데이터 확보 → 교과서 커리큘럼 매핑 → 학습 목표별 분류
2. **컴퓨터 언어**: 최신 논문 수집 → 핵심 기법 추출 → 우리 모델에 적용 가능성 분석
3. **통합**: 두 파이프라인의 데이터를 연계하여 하이브리드 학습 데이터 구성

## 솔직한 한계

- 실제 웹 스크래핑이나 논문 다운로드는 **사용자가 직접 수행**해야 합니다 (네트워크 제약으로 인해 AI가 직접 접근할 수 없음)
- 저작권이 있는 교과서나 논문은 **합법적인 경로**로만 수집해야 합니다
- 이 파이프라인은 **인프라 구축** 단계이며, 실제 데이터 양은 사용자의 수집 노력에 비례합니다
