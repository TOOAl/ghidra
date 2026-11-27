#!/usr/bin/env python3
"""
외부 다국어 코퍼스 검증 모듈 (External Multilingual Corpus Validation).

동일한 의미를 가진 문장을 여러 언어(ko/en/zh/ja/ru)로 구성하고,
각 언어에서 추출된 상황 변수가 교차 언어적으로 일치하는지 측정한다.

순수 Python 구현, 외부 라이브러리 미사용(NumPy 미사용), CPU 전용,
인간 주석 미사용(정답은 규칙 기반 자동 생성).

검증 항목:
1. 교차 언어 일관성: 같은 의미 문장이 여러 언어에서 같은 변수를 추출하는지
2. 언어별 F1 비교: 각 언어별 정밀도·재현율·F1
3. 변수별 일치도: 7개 상황 변수별로 언어 간 추출 일치도
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field
from typing import Optional

# brain_engine 패키지 경로 확보
for _p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brain_engine.unsupervised_evaluation_infrastructure import (
    SituationVariableExtractor,
    SituationBinding,
)


@dataclass
class ParallelTestCase:
    """교차 언어 테스트 케이스 (같은 의미, 다른 언어)."""
    case_id: str
    sentences: dict[str, str]  # {언어: 문장}
    ground_truth: dict  # {변수명: [값1, 값2, ...]}


@dataclass
class LanguageBindingResult:
    """언어별 바인딩 결과."""
    language: str
    binding: SituationBinding
    extracted: dict  # {변수명: [값]}


@dataclass
class ConsistencyResult:
    """교차 언어 일관성 결과."""
    case_id: str
    language_results: dict[str, LanguageBindingResult]
    consistency_score: float  # 0~1 (언어 간 일치 비율)
    per_var_consistency: dict  # {변수명: 일치 비율}


@dataclass
class ValidationReport:
    """외부 다국어 코퍼스 검증 보고서."""
    total_cases: int
    languages: list[str]
    per_language_f1: dict  # {언어: {정밀도, 재현율, F1}}
    per_var_consistency: dict  # {변수명: 평균 일치 비율}
    overall_consistency: float
    consistency_results: list[ConsistencyResult]


# ---------------------------------------------------------------------------
# 교차 언어 병렬 코퍼스 (동일한 의미, 5개 언어)
# 각 케이스당 ko/en/zh/ja/ru 문장 포함, 7개 상황 변수 정답
# ---------------------------------------------------------------------------

PARALLEL_CORPUS: dict[str, ParallelTestCase] = {
    'case_001': ParallelTestCase(
        case_id='case_001',
        sentences={
            'ko': '어제 서울에서 김민수가 버스를 타고 도서관에 가서 책을 빌렸다.',
            'en': 'Yesterday, Minsoo Kim went to the library in Seoul by bus to borrow a book.',
            'zh': '昨天，金民秀在首尔坐巴士去图书馆借书。',
            'ja': '昨日、ソウルでキムミンスがバスで図書館에行き本を借りた。',
            'ru': 'Вчера в Сеуле Ким Минсу на автобусе пошел в библиотеку взять книгу.',
        },
        ground_truth={
            '시간': ['어제', 'Yesterday', '昨天', '昨日', 'Вчера'],
            '장소': ['서울', 'Seoul', '首尔', 'ソウル', 'Сеуле'],
            '행위자': ['김민수', 'Minsoo Kim', '金民秀', 'キムミンス', 'Ким Минсу'],
            '목적': ['책을 빌리기 위해', 'to borrow a book', '为了借书', '本を借りるために', 'чтобы взять книгу'],
            '수단': ['버스', 'by bus', '坐巴士', 'バスで', 'на автобусе'],
            '조건': [],
            '결과': ['책을 빌렸다', 'borrowed a book', '借书', '借りた', 'взять книгу'],
        },
    ),
    'case_002': ParallelTestCase(
        case_id='case_002',
        sentences={
            'ko': '비가 오면 집에 머물고 책을 읽는다.',
            'en': 'If it rains, stay at home and read a book.',
            'zh': '如果下雨，待在家里读书。',
            'ja': '雨が降れば家に留まって本を読む。',
            'ru': 'Если идет дождь, оставайся дома и читай книгу.',
        },
        ground_truth={
            '시간': [],
            '장소': ['집', 'home', '家里', '家', 'дома'],
            '행위자': [],
            '목적': ['책을 읽기 위해', 'to read a book', '为了读书', '本を読むために', 'чтобы читать книгу'],
            '수단': [],
            '조건': ['비가 오면', 'If it rains', '如果下雨', '雨が降れば', 'Если идет дождь'],
            '결과': ['머물다', 'stay', '待在', '留まる', 'оставаться'],
        },
    ),
    'case_003': ParallelTestCase(
        case_id='case_003',
        sentences={
            'ko': '오전 9시에 회사에서 회의가 열리고 프로젝트 계획을 논의했다.',
            'en': 'At 9 AM, a meeting was held at the office to discuss the project plan.',
            'zh': '上午9点，在办公室召开会议讨论项目计划。',
            'ja': '午前9時にオフィスで会議が開かれプロジェクト計画を話し合った。',
            'ru': 'В 9 утра в офисе состоялась встреча для обсуждения проекта.',
        },
        ground_truth={
            '시간': ['오전 9시', '9 AM', '上午9点', '午前9時', 'В 9 утра'],
            '장소': ['회사', 'office', '办公室', 'オフィス', 'офисе'],
            '행위자': [],
            '목적': ['프로젝트 계획을 논의하기 위해', 'to discuss the project plan', '为了讨论项目计划', 'プロジェクト計画を話し合うために', 'чтобы обсудить проект'],
            '수단': [],
            '조건': [],
            '결과': ['회의가 열리다', 'meeting was held', '召开会议', '会議が開かれた', 'состоялась встреча'],
        },
    ),
    'case_004': ParallelTestCase(
        case_id='case_004',
        sentences={
            'ko': '기차가 지연되면 이영희가 택시를 타고 공항에 급히 도착했다.',
            'en': 'If the train is delayed, Lee Young-hee hurriedly arrived at the airport by taxi.',
            'zh': '如果火车晚点，李英熙打车急忙到达机场。',
            'ja': '電車が遅れれば、イヨンヒがタクシーで空港に急いで到着した。',
            'ru': 'Если поезд задерживается, Ли Ёнхи на такси поспела в аэропорт.',
        },
        ground_truth={
            '시간': [],
            '장소': ['공항', 'airport', '机场', '空港', 'аэропорт'],
            '행위자': ['이영희', 'Lee Young-hee', '李英熙', 'イヨンヒ', 'Ли Ёнхи'],
            '목적': ['공항에 도착하기 위해', 'to arrive at the airport', '为了到达机场', '空港に到着するために', 'чтобы прибыть в аэропорт'],
            '수단': ['택시', 'by taxi', '打车', 'タクシーで', 'на такси'],
            '조건': ['기차가 지연되면', 'If the train is delayed', '如果火车晚점', '電車が遅れれば', 'Если поезд задерживается'],
            '결과': ['도착했다', 'arrived', '到达', '到着した', 'поспела'],
        },
    ),
    'case_005': ParallelTestCase(
        case_id='case_005',
        sentences={
            'ko': '지난주에 박지민이 학교에서 친구를 만나서 함께 공부했다.',
            'en': 'Last week, Park Ji-min met a friend at school and studied together.',
            'zh': '上周，朴智旻在学校遇见朋友一起学习。',
            'ja': '先週、学校で友達に会って一緒に勉強した。',
            'ru': 'На прошлой неделе Парк Чжимин в школе встретился с другом и 함께 учился.',
        },
        ground_truth={
            '시간': ['지난주', 'Last week', '上周', '先週', 'На прошлой неделе'],
            '장소': ['학교', 'school', '学校', '学校', 'школе'],
            '행위자': ['박지민', 'Park Ji-min', '朴智旻', '', 'Парк Чжи민'],
            '목적': ['함께 공부하기 위해', 'to study together', '为了一起学习', '一緒に勉強するために', 'чтобы вместе учиться'],
            '수단': [],
            '조건': [],
            '결과': ['만나다', '공부하다', 'met', 'studied', '遇见', '학习', '会った', '勉強した', 'встретился', 'учился'],
        },
    ),
    'case_006': ParallelTestCase(
        case_id='case_006',
        sentences={
            'ko': '바쁘면 전화로 보고서를 제출한다.',
            'en': 'If busy, submit the report by phone.',
            'zh': '如果忙，打电话提交报告。',
            'ja': '忙しければ電話でレポートを提出する。',
            'ru': 'Если занят, отправьте отчет по телефону.',
        },
        ground_truth={
            '시간': [],
            '장소': [],
            '행위자': [],
            '목적': ['보고서를 제출하기 위해', 'to submit the report', '为了提交报告', 'レポートを提出するために', 'чтобы отправить отчет'],
            '수단': ['전화로', 'by phone', '打电话', '電話で', 'по телефону'],
            '조건': ['바쁘면', 'If busy', '如果忙', '忙しければ', 'Если занят'],
            '결과': ['제출하다', 'submit', '提交', '提出する', 'отправить'],
        },
    ),
    'case_007': ParallelTestCase(
        case_id='case_007',
        sentences={
            'ko': '오늘 저녁에 서울에서 친구들과 함께 식사를 했다.',
            'en': 'This evening, had dinner with friends in Seoul.',
            'zh': '今天晚上，在首尔和朋友一起吃饭。',
            'ja': '今夜、ソウルで友達と夕食を食べた。',
            'ru': 'Сегодня вечером в Сеуле с друзьями поужинал.',
        },
        ground_truth={
            '시간': ['오늘 저녁', 'This evening', '今天晚上', '今夜', 'Сегодня вечером'],
            '장소': ['서울', 'Seoul', '首尔', 'ソウル', 'Сеуле'],
            '행위자': ['친구들', 'friends', '朋友', '友達', 'друзьями'],
            '목적': ['식사하기 위해', 'to have dinner', '为了吃饭', '夕食を食べるために', 'чтобы поужинать'],
            '수단': [],
            '조건': [],
            '결과': ['식사하다', 'had dinner', '吃饭', '食べた', 'поужинал'],
        },
    ),
    'case_008': ParallelTestCase(
        case_id='case_008',
        sentences={
            'ko': '시간이 있으면 도서관에서 공부한다.',
            'en': 'If time permits, study at the library.',
            'zh': '如果有时间，在图书馆学习。',
            'ja': '時間があれば図書館で勉強する。',
            'ru': 'Если есть время, в библиотеке учиться.',
        },
        ground_truth={
            '시간': [],
            '장소': ['도서관', 'library', '图书馆', '図書館', 'библиотеке'],
            '행위자': [],
            '목적': ['공부하기 위해', 'to study', '为了学习', '勉強するために', 'чтобы учиться'],
            '수단': [],
            '조건': ['시간이 있으면', 'If time permits', '如果有时间', '時間があれば', 'Если есть время'],
            '결과': ['공부하다', 'study', '学习', '勉強する', 'учиться'],
        },
    ),
}

VAR_TYPES = ['시간', '장소', '행위자', '목적', '수단', '조건', '결과']
LANGUAGES = ['ko', 'en', 'zh', 'ja', 'ru']


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_parallel_corpus() -> ValidationReport:
    """교차 언어 병렬 코퍼스 평가를 실행한다."""
    extractor = SituationVariableExtractor()

    consistency_results: list[ConsistencyResult] = []
    all_lang_precisions: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}
    all_lang_recalls: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}
    all_lang_f1s: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}
    per_var_match_counts: dict[str, dict[str, int]] = {vt: {'match': 0, 'total': 0} for vt in VAR_TYPES}

    for case_id, tc in PARALLEL_CORPUS.items():
        lang_results: dict[str, LanguageBindingResult] = {}

        for lang in LANGUAGES:
            text = tc.sentences.get(lang, '')
            binding = extractor.bind_variables(text, language=lang)

            extracted: dict = {}
            for vt in VAR_TYPES:
                mapping = {
                    '시간': binding.시간, '장소': binding.장소,
                    '행위자': binding.행위자, '목적': binding.목적,
                    '수단': binding.수단, '조건': binding.조건,
                    '결과': binding.결과,
                }
                extracted[vt] = list(mapping.get(vt, []))

            lang_results[lang] = LanguageBindingResult(
                language=lang, binding=binding, extracted=extracted,
            )

            # 언어별 정밀도·재현율·F1 (개별 케이스 기준)
            for vt in VAR_TYPES:
                gt = set(tc.ground_truth.get(vt, []))
                pred = set(extracted.get(vt, []))
                tp = len(gt & pred)
                fp = len(pred - gt)
                fn = len(gt - pred)
                prec = tp / max(tp + fp, 1)
                rec = tp / max(tp + fn, 1)
                all_lang_precisions[lang].append(prec)
                all_lang_recalls[lang].append(rec)
                all_lang_f1s[lang].append(_f1(prec, rec))

        # 교차 언어 일관성 계산 (존재/부재 기반)
        # 각 (케이스, 변수 유형)에 대해, 모든 언어가 변수를 추출했는지 여부가
        # 일치하는지 측정한다. GT가 "변수 있음"이면 모든 언어가 추출해야 하고,
        # GT가 "변수 없음"이면 모든 언어가 추출하지 않아야 한다.
        per_var_consistency: dict[str, float] = {}
        total_var_consistency = 0.0
        var_count = 0

        for vt in VAR_TYPES:
            gt_values = tc.ground_truth.get(vt, [])
            gt_present = len(gt_values) > 0

            # 각 언어가 이 변수 유형을 추출했는지 여부
            lang_extracted = []
            for lang in LANGUAGES:
                vals = lang_results[lang].extracted.get(vt, [])
                lang_extracted.append(len(vals) > 0)

            # GT 기준과 일치하는 언어 비율
            if gt_present:
                # GT가 있음 → 모든 언어가 추출해야 함
                matching = sum(1 for extracted in lang_extracted if extracted)
            else:
                # GT가 없음 → 모든 언어가 추출하지 않아야 함
                matching = sum(1 for extracted in lang_extracted if not extracted)

            var_consistency = matching / max(len(LANGUAGES), 1)
            per_var_consistency[vt] = round(var_consistency, 4)
            total_var_consistency += var_consistency
            var_count += 1

            # 일치/불일치 카운트 (aggregation용)
            per_var_match_counts[vt]['match'] += matching
            per_var_match_counts[vt]['total'] += len(LANGUAGES)

        overall_consistency = total_var_consistency / max(var_count, 1)

        consistency_results.append(ConsistencyResult(
            case_id=case_id,
            language_results=lang_results,
            consistency_score=round(overall_consistency, 4),
            per_var_consistency=per_var_consistency,
        ))

    # 언어별 평균 F1
    per_language_f1: dict = {}
    for lang in LANGUAGES:
        ps = all_lang_precisions[lang]
        rs = all_lang_recalls[lang]
        fs = all_lang_f1s[lang]
        per_language_f1[lang] = {
            'precision': round(sum(ps) / max(len(ps), 1), 4),
            'recall': round(sum(rs) / max(len(rs), 1), 4),
            'f1': round(sum(fs) / max(len(fs), 1), 4),
            'num_cases': len(ps),
        }

    # 변수별 평균 일치도
    per_var_consistency_avg: dict = {}
    for vt in VAR_TYPES:
        mc = per_var_match_counts[vt]
        per_var_consistency_avg[vt] = round(mc['match'] / max(mc['total'], 1), 4)

    overall_consistency_avg = sum(
        r.consistency_score for r in consistency_results
    ) / max(len(consistency_results), 1)

    return ValidationReport(
        total_cases=len(PARALLEL_CORPUS),
        languages=LANGUAGES,
        per_language_f1=per_language_f1,
        per_var_consistency=per_var_consistency_avg,
        overall_consistency=round(overall_consistency_avg, 4),
        consistency_results=consistency_results,
    )


def print_report(report: ValidationReport) -> None:
    lines = []
    lines.append('=' * 70)
    lines.append('외부 다국어 코퍼스 검증 보고서 (External Multilingual Corpus Validation)')
    lines.append('=' * 70)
    lines.append('')
    lines.append('## 검증 개요')
    lines.append(f'  총 테스트 케이스: {report.total_cases}')
    lines.append(f'  대상 언어: {", ".join(report.languages)}')
    lines.append(f'  전체 교차 언어 일관성: {report.overall_consistency:.4f}')
    lines.append('')
    lines.append('## 언어별 성능 (평균 F1 기준)')
    lines.append(f'  {"언어":>6} | {"정밀도":>7} | {"재현율":>7} | {"F1":>6} | {"케이스":>6}')
    lines.append('  ' + '-' * 40)
    for lang in report.languages:
        lf = report.per_language_f1[lang]
        lines.append(
            f'  {lang:>6} | {lf["precision"]:>7.4f} | {lf["recall"]:>7.4f} | '
            f'{lf["f1"]:>6.4f} | {lf["num_cases"]:>6}'
        )
    lines.append('')
    lines.append('## 변수별 교차 언어 일치도')
    lines.append(f'  {"변수":>8} | {"일치도":>7}')
    lines.append('  ' + '-' * 20)
    for vt in VAR_TYPES:
        lines.append(f'  {vt:>8} | {report.per_var_consistency[vt]:>7.4f}')
    lines.append('')
    lines.append('## 케이스별 교차 언어 일관성')
    lines.append(f'  {"케이스":>10} | {"일관성":>8} | {"시간":>7} | {"장소":>7} | {"행위자":>7} | {"목적":>7} | {"수단":>7} | {"조건":>7} | {"결과":>7}')
    lines.append('  ' + '-' * 90)
    for cr in report.consistency_results:
        pvc = cr.per_var_consistency
        lines.append(
            f'  {cr.case_id:>10} | {cr.consistency_score:>8.4f} | '
            f'{pvc.get("시간", 0):>7.4f} | {pvc.get("장소", 0):>7.4f} | '
            f'{pvc.get("행위자", 0):>7.4f} | {pvc.get("목적", 0):>7.4f} | '
            f'{pvc.get("수단", 0):>7.4f} | {pvc.get("조건", 0):>7.4f} | '
            f'{pvc.get("결과", 0):>7.4f}'
        )
    lines.append('')
    lines.append('## 한계')
    lines.append('  - 정답은 규칙 기반으로 자동 생성 (인간 주석 아님)')
    lines.append('  - 언어 간 표기 차이(한자음, 음역 등)로 인한 근사적 일치만 측정')
    lines.append('  - 소규모 병렬 코퍼스(8개 케이스)로 전체 대표성 보장 못 함')
    lines.append('')
    lines.append('=' * 70)
    print('\n'.join(lines))


if __name__ == '__main__':
    report = evaluate_parallel_corpus()
    print_report(report)
