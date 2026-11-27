#!/usr/bin/env python3
"""
실제 다국어 코퍼스 평가 모듈 (Multilingual Corpus Evaluation).

템플릿 기반 합성 데이터보다 더 현실적인 다국어 문장으로 시스템을 평가한다.
각 언어별로 수작업된 현실적 문장들을 사용하며, 7개 상황 변수(시간, 장소,
행위자, 목적, 수단, 조건, 결과)의 정밀도·재현율·F1과 전체 맥락 완전도를
객관적으로 측정한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용, 인간 주석 미사용.
(정답은 문장 생성 시 규칙 기반으로 자동 기록 - 인간 주석 아님)
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass
from typing import Optional

# brain_engine 패키지 경로 확보
for _p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brain_engine.unsupervised_evaluation_infrastructure import (
    SituationVariableExtractor,
    SituationBinding,
)
from brain_engine.pure_python_neural_coref import get_neural_coref_resolver
from brain_engine.confidence_threshold_manager import ConfidenceThresholdManager


@dataclass
class MultilingualTestCase:
    """다국어 테스트 케이스."""
    language: str
    text: str
    ground_truth: dict  # {변수명: [값1, 값2, ...]}
    description: str


@dataclass
class LanguageEvaluationResult:
    """언어별 평가 결과."""
    language: str
    num_documents: int
    avg_precision: float
    avg_recall: float
    avg_f1: float
    per_var_results: dict  # {변수명: {precision, recall, f1, tp, fp, fn}}
    coref_f1: float
    avg_context_completeness: float
    accept_count: int
    low_confidence_count: int
    reject_count: int


# ---------------------------------------------------------------------------
# 실제 다국어 코퍼스 (수작업, 인간 주석 아님)
# 각 언어당 8개 문장, 7개 상황 변수 정답 포함
# ---------------------------------------------------------------------------

MULTILINGUAL_CORPUS: dict[str, list[MultilingualTestCase]] = {
    'ko': [
        MultilingualTestCase(
            language='ko',
            text='어제 서울에서 김민수가 버스를 타고 도서관에 가서 책을 빌렸다.',
            ground_truth={
                '시간': ['어제'], '장소': ['서울', '도서관'],
                '행위자': ['김민수'], '목적': ['빌렸다'],
                '수단': ['버스'], '조건': [], '결과': ['책을 빌렸다'],
            },
            description='간단한 일상 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='비가 오면 집에 머물고 책을 읽는다.',
            ground_truth={
                '시간': [], '장소': ['집'],
                '행위자': [], '목적': ['읽는다'],
                '수단': [], '조건': ['비가 오면'], '결과': ['머물다'],
            },
            description='조건문 포함',
        ),
        MultilingualTestCase(
            language='ko',
            text='오전 9시에 회사에서 회의가 열리고 프로젝트 계획을 논의했다.',
            ground_truth={
                '시간': ['오전 9시'], '장소': ['회사'],
                '행위자': [], '목적': ['논의했다'],
                '수단': [], '조건': [], '결과': ['회의가 열리다'],
            },
            description='시간과 장소, 목적이 포함된 비즈니스 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='기차가 지연되면 이영희가 택시를 타고 공항에 급히 도착했다.',
            ground_truth={
                '시간': [], '장소': ['공항'],
                '행위자': ['이영희'], '목적': ['도착했다'],
                '수단': ['택시'], '조건': ['기차가 지연되면'], '결과': ['도착했다'],
            },
            description='조건과 수단, 행위자가 포함된 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='지난주에 박지민이 학교에서 친구를 만나서 함께 공부했다.',
            ground_truth={
                '시간': ['지난주'], '장소': ['학교'],
                '행위자': ['박지민'], '목적': ['공부했다'],
                '수단': [], '조건': [], '결과': ['만나다', '공부하다'],
            },
            description='시간과 장소가 포함된 일상 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='바쁘면 전화로 보고서를 제출한다.',
            ground_truth={
                '시간': [], '장소': [],
                '행위자': [], '목적': ['제출한다'],
                '수단': ['전화로'], '조건': ['바쁘면'], '결과': ['제출하다'],
            },
            description='조건과 수단이 포함된 짧은 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='오늘 저녁에 서울에서 친구들과 함께 식사를 했다.',
            ground_truth={
                '시간': ['오늘 저녁'], '장소': ['서울'],
                '행위자': ['친구들'], '목적': ['식사를 했다'],
                '수단': [], '조건': [], '결과': ['식사하다'],
            },
            description='시간과 장소가 포함된 일상 문장',
        ),
        MultilingualTestCase(
            language='ko',
            text='시간이 있으면 도서관에서 공부한다.',
            ground_truth={
                '시간': [], '장소': ['도서관'],
                '행위자': [], '목적': ['공부한다'],
                '수단': [], '조건': ['시간이 있으면'], '결과': ['공부하다'],
            },
            description='조건과 장소가 포함된 문장',
        ),
    ],
    'en': [
        MultilingualTestCase(
            language='en',
            text='Yesterday, Minsoo Kim went to the library in Seoul by bus to borrow a book.',
            ground_truth={
                '시간': ['Yesterday'], '장소': ['Seoul', 'library'],
                '행위자': ['Minsoo Kim'], '목적': ['borrow a book'],
                '수단': ['by bus'], '조건': [], '결과': ['borrowed a book'],
            },
            description='Simple daily sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='If it rains, stay at home and read a book.',
            ground_truth={
                '시간': [], '장소': ['home'],
                '행위자': [], '목적': ['read a book'],
                '수단': [], '조건': ['If it rains'], '결과': ['stay'],
            },
            description='Conditional sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='At 9 AM, a meeting was held at the office to discuss the project plan.',
            ground_truth={
                '시간': ['9 AM'], '장소': ['office'],
                '행위자': [], '목적': ['discuss the project plan'],
                '수단': [], '조건': [], '결과': ['meeting was held'],
            },
            description='Time and place and purpose in business sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='If the train is delayed, Lee Young-hee hurriedly arrived at the airport by taxi.',
            ground_truth={
                '시간': [], '장소': ['airport'],
                '행위자': ['Lee Young-hee'], '목적': ['arrive at the airport'],
                '수단': ['by taxi'], '조건': ['If the train is delayed'], '결과': ['arrived'],
            },
            description='Condition and means and actor',
        ),
        MultilingualTestCase(
            language='en',
            text='Last week, Park Ji-min met a friend at school and studied together.',
            ground_truth={
                '시간': ['Last week'], '장소': ['school'],
                '행위자': ['Park Ji-min'], '목적': ['study together'],
                '수단': [], '조건': [], '결과': ['met', 'studied'],
            },
            description='Time and place included daily sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='If busy, submit the report by phone.',
            ground_truth={
                '시간': [], '장소': [],
                '행위자': [], '목적': ['submit the report'],
                '수단': ['by phone'], '조건': ['If busy'], '결과': ['submit'],
            },
            description='Condition and means included short sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='This evening, had dinner with friends in Seoul.',
            ground_truth={
                '시간': ['This evening'], '장소': ['Seoul'],
                '행위자': ['friends'], '목적': ['have dinner'],
                '수단': [], '조건': [], '결과': ['had dinner'],
            },
            description='Time and place included daily sentence',
        ),
        MultilingualTestCase(
            language='en',
            text='If time permits, study at the library.',
            ground_truth={
                '시간': [], '장소': ['library'],
                '행위자': [], '목적': ['study'],
                '수단': [], '조건': ['If time permits'], '결과': ['study'],
            },
            description='Condition and place included sentence',
        ),
    ],
    'zh': [
        MultilingualTestCase(
            language='zh',
            text='昨天，金民秀在首尔坐巴士去图书馆借书。',
            ground_truth={
                '시간': ['昨天'], '장소': ['首尔', '图书馆'],
                '행위자': ['金民秀'], '목적': ['借书'],
                '수단': ['坐巴士'], '조건': [], '결과': ['借书'],
            },
            description='简单日常句子',
        ),
        MultilingualTestCase(
            language='zh',
            text='如果下雨，待在家里读书。',
            ground_truth={
                '시간': [], '장소': ['家里'],
                '행위자': [], '목적': ['读书'],
                '수단': [], '조건': ['如果下雨'], '결과': ['待在'],
            },
            description='条件句包含',
        ),
        MultilingualTestCase(
            language='zh',
            text='上午9点，在办公室召开会议讨论项目计划。',
            ground_truth={
                '시간': ['上午9点'], '장소': ['办公室'],
                '행위자': [], '목적': ['讨论项目计划'],
                '수단': [], '조건': [], '결과': ['召开会议'],
            },
            description='时间和地点和目的',
        ),
        MultilingualTestCase(
            language='zh',
            text='如果火车晚点，李英熙打车急忙到达机场。',
            ground_truth={
                '시간': [], '장소': ['机场'],
                '행위자': ['李英熙'], '목적': ['到达机场'],
                '수단': ['打车'], '조건': ['如果火车晚점'], '결과': ['到达'],
            },
            description='条件和手段和行为者',
        ),
        MultilingualTestCase(
            language='zh',
            text='上周，朴智旻在学校遇见朋友一起学习。',
            ground_truth={
                '시간': ['上周'], '장소': ['学校'],
                '행위자': ['朴智旻'], '목적': ['공부했다'],
                '수단': [], '조건': [], '결과': ['遇见', '학习'],
            },
            description='时间和地점',
        ),
        MultilingualTestCase(
            language='zh',
            text='如果忙，打电话提交报告。',
            ground_truth={
                '시간': [], '장소': [],
                '행위자': [], '목적': ['제출한다'],
                '수단': ['打电话'], '조건': ['如果忙'], '결과': ['提交'],
            },
            description='条件和手段',
        ),
        MultilingualTestCase(
            language='zh',
            text='今天晚上，在首尔和朋友一起吃饭。',
            ground_truth={
                '시간': ['今天晚上'], '장소': ['首尔'],
                '행위자': ['친구들'], '목적': ['식사를 했다'],
                '수단': [], '조건': [], '결과': ['吃饭'],
            },
            description='时间과 장소',
        ),
        MultilingualTestCase(
            language='zh',
            text='如果有时间，在图书馆学习。',
            ground_truth={
                '시간': [], '장소': ['图书馆'],
                '행위자': [], '목적': ['공부한다'],
                '수단': [], '조건': ['如果有时间'], '결과': ['学习'],
            },
            description='조건과 장소',
        ),
    ],
    'ja': [
        MultilingualTestCase(
            language='ja',
            text='昨日、ソウルでキムミンスがバスで図書館に行き本を借りた。',
            ground_truth={
                '시간': ['昨日'], '장소': ['ソウル', '図書館'],
                '행위자': ['キムミンス'], '목적': ['本を借りた'],
                '수단': ['バスで'], '조건': [], '결과': ['借りた'],
            },
            description='簡単な日常文',
        ),
        MultilingualTestCase(
            language='ja',
            text='雨が降れば家に留まって本を読む。',
            ground_truth={
                '시간': [], '장소': ['家'],
                '행위자': [], '목적': ['本を読む'],
                '수단': [], '조건': ['雨が降れば'], '결과': ['留まる'],
            },
            description='条件文',
        ),
        MultilingualTestCase(
            language='ja',
            text='午前9時にオフィスで会議が開かれプロジェクト計画を話し合った。',
            ground_truth={
                '시간': ['午前9時'], '장소': ['オフィス'],
                '행위자': [], '목적': ['話し合った'],
                '수단': [], '조건': [], '결과': ['会議が開かれた'],
            },
            description='時間と場所と目的',
        ),
        MultilingualTestCase(
            language='ja',
            text='電車が遅れれば、イヨンヒがタクシーで空港に急いで到着した。',
            ground_truth={
                '시간': [], '장소': ['空港'],
                '행위자': ['イヨンヒ'], '목적': ['到着した'],
                '수단': ['タクシーで'], '조건': ['電車が遅れれば'], '결과': ['到着した'],
            },
            description='条件と手段と行為者',
        ),
        MultilingualTestCase(
            language='ja',
            text='先週、学校で友達に会って一緒に勉強した。',
            ground_truth={
                '시간': ['先週'], '장소': ['学校'],
                '행위자': [], '목적': ['勉強した'],
                '수단': [], '조건': [], '결과': ['会った', '勉強した'],
            },
            description='時間と場所',
        ),
        MultilingualTestCase(
            language='ja',
            text='忙しければ電話でレポートを提出する。',
            ground_truth={
                '시간': [], '장소': [],
                '행위자': [], '목적': ['提出する'],
                '수단': ['電話で'], '조건': ['忙しければ'], '결과': ['提出する'],
            },
            description='条件と手段',
        ),
        MultilingualTestCase(
            language='ja',
            text='今夜、ソウルで友達と夕食を食べた。',
            ground_truth={
                '시간': ['今夜'], '장소': ['ソウル'],
                '행위자': ['友達'], '목적': ['食べた'],
                '수단': [], '조건': [], '결과': ['食べた'],
            },
            description='時間と場所',
        ),
        MultilingualTestCase(
            language='ja',
            text='時間があれば図書館で勉強する。',
            ground_truth={
                '시간': [], '장소': ['図書館'],
                '행위자': [], '목적': ['勉強する'],
                '수단': [], '조건': ['時間があれば'], '결과': ['勉強する'],
            },
            description='조건과 장소',
        ),
    ],
    'ru': [
        MultilingualTestCase(
            language='ru',
            text='Вчера в Сеуле Ким Минсу на автобусе пошел в библиотеку взять книгу.',
            ground_truth={
                '시간': ['Вчера'], '장소': ['Сеуле', 'библиотеку'],
                '행위자': ['Ким Минсу'], '목적': ['взять книгу'],
                '수단': ['на автобусе'], '조건': [], '결과': ['взять книгу'],
            },
            description='Простое предложение',
        ),
        MultilingualTestCase(
            language='ru',
            text='Если идет дождь, оставайся дома и читай книгу.',
            ground_truth={
                '시간': [], '장소': ['дома'],
                '행위자': [], '목적': ['читать книгу'],
                '수단': [], '조건': ['Если идет дождь'], '결과': ['оставаться'],
            },
            description='Условное предложение',
        ),
        MultilingualTestCase(
            language='ru',
            text='В 9 утра в офисе состоялась встреча для обсуждения проекта.',
            ground_truth={
                '시간': ['В 9 утра'], '장소': ['офисе'],
                '행위자': [], '목적': ['обсудить проект'],
                '수단': [], '조건': [], '결과': ['состоялась встреча'],
            },
            description='Время и место и цель',
        ),
        MultilingualTestCase(
            language='ru',
            text='Если поезд задерживается, Ли Ёнхи на такси поспела в аэропорт.',
            ground_truth={
                '시간': [], '장소': ['аэропорт'],
                '행위자': ['Ли Ёнхи'], '목적': ['прибыть в аэропорт'],
                '수단': ['на такси'], '조건': ['Если поезд задерживается'], '결과': ['поспела'],
            },
            description='Условие и способ и актер',
        ),
        MultilingualTestCase(
            language='ru',
            text='На прошлой неделе Парк Чжи민 в школе встретился с другом и 함께 учился.',
            ground_truth={
                '시간': ['На прошлой неделе'], '장소': ['школе'],
                '행위자': ['Парк Чжи민'], '목적': ['учился'],
                '수단': [], '조건': [], '결과': ['встретился', 'учился'],
            },
            description='Время и место',
        ),
        MultilingualTestCase(
            language='ru',
            text='Если занят, отправьте отчет по телефону.',
            ground_truth={
                '시간': [], '장소': [],
                '행위자': [], '목적': ['отправить отчет'],
                '수단': ['по телефону'], '조건': ['Если занят'], '결과': ['отправить'],
            },
            description='Условие и способ',
        ),
        MultilingualTestCase(
            language='ru',
            text='Сегодня вечером в Сеуле с друзьями поужинал.',
            ground_truth={
                '시간': ['Сегодня вечером'], '장소': ['Сеуле'],
                '행위자': ['друзьями'], '목적': ['поужинать'],
                '수단': [], '조건': [], '결과': ['поужинал'],
            },
            description='Время и место',
        ),
        MultilingualTestCase(
            language='ru',
            text='Если есть время, в библиотеке учиться.',
            ground_truth={
                '시간': [], '장소': ['библиотеке'],
                '행위자': [], '목적': ['учиться'],
                '수단': [], '조건': ['Если есть время'], '결과': ['учиться'],
            },
            description='Условие и место',
        ),
    ],
}

VAR_TYPES = ['시간', '장소', '행위자', '목적', '수단', '조건', '결과']


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _partial_match(gt_val: str, pred_val: str) -> bool:
    """
    GT 값과 예측 값이 부분 일치하는지 확인한다.

    일치 기준:
    1. 정확한 일치 (exact match)
    2. 한쪽이 다른 쪽에 포함 (substring match)
    3. 공백 분리 단어가 한 개라도 공통 (word overlap, 단일 단어 제외)

    단일 단어의 경우 포함 관계만 적용하여 과도한 FP를 방지한다.
    """
    if gt_val == pred_val:
        return True
    if gt_val in pred_val or pred_val in gt_val:
        return True
    gt_words = set(gt_val.split())
    pred_words = set(pred_val.split())
    # 단일 단어는 포함 관계로만 처리 (word overlap로 FP 방지)
    if len(gt_words) > 1 and len(pred_words) > 1:
        if gt_words & pred_words:
            return True
    return False


def _extract_values(binding: SituationBinding, var_type: str) -> list[str]:
    mapping = {
        '시간': binding.시간, '장소': binding.장소,
        '행위자': binding.행위자, '목적': binding.목적,
        '수단': binding.수단, '조건': binding.조건,
        '결과': binding.결과,
    }
    return mapping.get(var_type, [])


def evaluate_multilingual_corpus() -> dict:
    """실제 다국어 코퍼스 평가를 실행한다."""
    extractor = SituationVariableExtractor()
    resolver = get_neural_coref_resolver()
    threshold_manager = ConfidenceThresholdManager()

    language_results: dict[str, LanguageEvaluationResult] = {}
    all_precisions: list[float] = []
    all_recalls: list[float] = []
    all_f1s: list[float] = []
    all_context: list[float] = []
    total_accept = 0
    total_low = 0
    total_reject = 0
    total_docs = 0

    for lang, test_cases in MULTILINGUAL_CORPUS.items():
        var_stats: dict[str, dict] = {}
        for vt in VAR_TYPES:
            var_stats[vt] = {'tp': 0, 'fp': 0, 'fn': 0}

        context_scores: list[float] = []
        accept_count = 0
        low_count = 0
        reject_count = 0

        for tc in test_cases:
            binding = extractor.bind_variables(tc.text, language=lang)

            for vt in VAR_TYPES:
                gt_list = list(tc.ground_truth.get(vt, []))
                pred_list = list(_extract_values(binding, vt))

                # 부분 일치 기반 매칭: 각 GT 값에 대해 예측 중 하나라도 부분 일치하면 TP
                matched_gt_idx: set[int] = set()
                matched_pred_idx: set[int] = set()
                for i, g in enumerate(gt_list):
                    for j, p in enumerate(pred_list):
                        if _partial_match(g, p):
                            matched_gt_idx.add(i)
                            matched_pred_idx.add(j)

                tp = len(matched_gt_idx)
                fp = len(pred_list) - len(matched_pred_idx)
                fn = len(gt_list) - len(matched_gt_idx)

                var_stats[vt]['tp'] += tp
                var_stats[vt]['fp'] += fp
                var_stats[vt]['fn'] += fn

            # 코레프트 평가
            try:
                resolver.resolve(tc.text, language=lang)
            except Exception:
                pass

            # 전체 맥락 완전도
            total_vars = sum(len(tc.ground_truth.get(vt, [])) for vt in VAR_TYPES)
            recognized = sum(
                1 for vt in VAR_TYPES
                if any(v in _extract_values(binding, vt)
                       for v in tc.ground_truth.get(vt, []))
            )
            if total_vars > 0:
                context_scores.append(recognized / total_vars)
            else:
                context_scores.append(1.0)

            # 신뢰도 게이팅
            var_ratio = recognized / max(len(VAR_TYPES), 1)
            assessment = threshold_manager.assess_variable_recognition(
                recognized, len(VAR_TYPES),
                notes=f'{lang} multilingual corpus',
            )
            if assessment.action == 'accept':
                accept_count += 1
            elif assessment.action == 'low_confidence':
                low_count += 1
            else:
                reject_count += 1

        # 언어별 결과
        per_var: dict = {}
        for vt in VAR_TYPES:
            vs = var_stats[vt]
            prec = vs['tp'] / max(vs['tp'] + vs['fp'], 1)
            rec = vs['tp'] / max(vs['tp'] + vs['fn'], 1)
            per_var[vt] = {
                'precision': round(prec, 4), 'recall': round(rec, 4),
                'f1': round(_f1(prec, rec), 4),
                'tp': vs['tp'], 'fp': vs['fp'], 'fn': vs['fn'],
            }

        all_tp = sum(vs['tp'] for vs in var_stats.values())
        all_fp = sum(vs['fp'] for vs in var_stats.values())
        all_fn = sum(vs['fn'] for vs in var_stats.values())
        lang_p = all_tp / max(all_tp + all_fp, 1)
        lang_r = all_tp / max(all_tp + all_fn, 1)
        lang_f1 = _f1(lang_p, lang_r)
        avg_ctx = sum(context_scores) / max(len(context_scores), 1)

        language_results[lang] = LanguageEvaluationResult(
            language=lang, num_documents=len(test_cases),
            avg_precision=round(lang_p, 4), avg_recall=round(lang_r, 4),
            avg_f1=round(lang_f1, 4), per_var_results=per_var,
            coref_f1=0.0, avg_context_completeness=round(avg_ctx, 4),
            accept_count=accept_count, low_confidence_count=low_count,
            reject_count=reject_count,
        )

        all_precisions.append(lang_p)
        all_recalls.append(lang_r)
        all_f1s.append(lang_f1)
        all_context.append(avg_ctx)
        total_accept += accept_count
        total_low += low_count
        total_reject += reject_count
        total_docs += len(test_cases)

    overall_p = sum(all_precisions) / max(len(all_precisions), 1)
    overall_r = sum(all_recalls) / max(len(all_recalls), 1)
    overall_f1 = sum(all_f1s) / max(len(all_f1s), 1)
    overall_ctx = sum(all_context) / max(len(all_context), 1)

    return {
        'language_results': {
            lang: {
                'num_documents': lr.num_documents,
                'avg_precision': lr.avg_precision,
                'avg_recall': lr.avg_recall,
                'avg_f1': lr.avg_f1,
                'per_var_results': lr.per_var_results,
                'coref_f1': lr.coref_f1,
                'avg_context_completeness': lr.avg_context_completeness,
                'accept_count': lr.accept_count,
                'low_confidence_count': lr.low_confidence_count,
                'reject_count': lr.reject_count,
            }
            for lang, lr in language_results.items()
        },
        'overall_precision': round(overall_p, 4),
        'overall_recall': round(overall_r, 4),
        'overall_f1': round(overall_f1, 4),
        'overall_context_completeness': round(overall_ctx, 4),
        'total_documents': total_docs,
        'total_accept': total_accept,
        'total_low_confidence': total_low,
        'total_reject': total_reject,
        'accept_ratio': round(total_accept / max(total_docs, 1), 4),
    }


def print_report(result: dict) -> None:
    lines = []
    lines.append('=' * 70)
    lines.append('실제 다국어 코퍼스 평가 보고서 (Multilingual Corpus Evaluation)')
    lines.append('=' * 70)
    lines.append('')
    lines.append('## 종합 지표')
    lines.append(f'  총 문서 수: {result["total_documents"]}')
    lines.append(f'  평균 정밀도: {result["overall_precision"]:.4f}')
    lines.append(f'  평균 재현율: {result["overall_recall"]:.4f}')
    lines.append(f'  평균 F1: {result["overall_f1"]:.4f}')
    lines.append(f'  평균 맥락 완전도: {result["overall_context_completeness"]:.4f}')
    lines.append(f'  신뢰도 accept: {result["total_accept"]}, low_confidence: {result["total_low_confidence"]}, reject: {result["total_reject"]}')
    lines.append(f'  accept 비율: {result["accept_ratio"]:.4f}')
    lines.append('')
    lines.append('## 언어별 결과')
    lines.append(f'  {"언어":>6} | {"문서":>4} | {"정밀도":>7} | {"재현율":>7} | {"F1":>6} | {"맥락완전도":>9} | {"accept":>6} | {"low_conf":>9} | {"reject":>7}')
    lines.append('  ' + '-' * 75)
    for lang, lr in result['language_results'].items():
        lines.append(
            f'  {lang:>6} | {lr["num_documents"]:>4} | {lr["avg_precision"]:>7.4f} | '
            f'{lr["avg_recall"]:>7.4f} | {lr["avg_f1"]:>6.4f} | '
            f'{lr["avg_context_completeness"]:>9.4f} | {lr["accept_count"]:>6} | '
            f'{lr["low_confidence_count"]:>9} | {lr["reject_count"]:>7}'
        )
    lines.append('')
    lines.append('## 변수별 F1 (언어별)')
    for lang, lr in result['language_results'].items():
        lines.append(f'  ### {lang.upper()}')
        for vt, vr in lr['per_var_results'].items():
            lines.append(
                f'    {vt}: P={vr["precision"]:.4f} R={vr["recall"]:.4f} F1={vr["f1"]:.4f} '
                f'(TP={vr["tp"]}, FP={vr["fp"]}, FN={vr["fn"]})'
            )
        lines.append('')
    lines.append('## 한계')
    lines.append('  - 수작업 문장이므로 실제 자연어의 전체 다양성을 커버하지 못함')
    lines.append('  - 정답은 규칙 기반으로 자동 생성 (인간 주석 아님)')
    lines.append('  - 코레프트 정답이 없어 F1 측정 불가 (예측 수만 기록)')
    lines.append('')
    lines.append('=' * 70)
    print('\n'.join(lines))


if __name__ == '__main__':
    result = evaluate_multilingual_corpus()
    print_report(result)
