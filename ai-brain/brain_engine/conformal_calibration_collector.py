#!/usr/bin/env python3
"""
Conformal Prediction 교정 데이터 수집 모듈 (Conformal Calibration Data Collector).

다국어 코퍼스 평가 결과에서 confidence-accuracy 쌍을 수집하여
ConformalThresholdAdjuster의 교정 데이터셋을 구축한다.

수집 항목:
- 각 (언어, 변수 유형, 케이스)별 신뢰도 점수와 정확 여부
- 전체 맥락 완전도 기반 신뢰도
- 변수 인식 비율 기반 신뢰도

순수 Python 구현, 외부 라이브러리 미사용(NumPy 미사용), CPU 전용.

Conformal Prediction 원리 (arXiv:2502.06884v1):
- 교정 데이터에서 순응도 점수 계산
- (1-α) 분위수를 임계값으로 사용
- 수용된 예측의 정확도가 1-α 이상임을 보장
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

# brain_engine 패키지 경로 확보
for _p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brain_engine.unsupervised_evaluation_infrastructure import (
    SituationVariableExtractor,
    SituationBinding,
)
from brain_engine.confidence_module import (
    ConfidenceThresholdManager,
    ConformalThresholdAdjuster,
    get_conformal_adjuster,
)
from brain_engine.multilingual_corpus_evaluation import (
    MULTILINGUAL_CORPUS,
    VAR_TYPES,
    _f1,
    _extract_values,
)


@dataclass
class CalibrationRecord:
    """개별 교정 데이터 레코드."""
    case_id: str
    language: str
    variable_type: str
    confidence: float      # 모델의 신뢰도 점수 (0~1)
    is_correct: bool       # 실제 정확 여부 (예측이 GT와 일치하는지)
    module_name: str       # 평가 모듈 이름
    extracted_value: str   # 추출된 값
    ground_truth_value: str  # 정답 값
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class CalibrationDataset:
    """교정 데이터셋."""
    records: list[CalibrationRecord] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    total_records: int = 0
    correct_count: int = 0
    avg_confidence: float = 0.0

    def add_record(self, record: CalibrationRecord) -> None:
        self.records.append(record)
        self.total_records = len(self.records)
        self.correct_count = sum(1 for r in self.records if r.is_correct)
        if self.total_records > 0:
            self.avg_confidence = sum(r.confidence for r in self.records) / self.total_records

    def to_dict(self) -> dict:
        return {
            'created_at': self.created_at,
            'total_records': self.total_records,
            'correct_count': self.correct_count,
            'accuracy': round(self.correct_count / max(self.total_records, 1), 4),
            'avg_confidence': round(self.avg_confidence, 4),
            'records': [asdict(r) for r in self.records],
        }

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'CalibrationDataset':
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        dataset = cls(
            created_at=data.get('created_at', ''),
            total_records=data.get('total_records', 0),
            correct_count=data.get('correct_count', 0),
            avg_confidence=data.get('avg_confidence', 0.0),
        )
        for r in data.get('records', []):
            dataset.records.append(CalibrationRecord(**r))
        return dataset


class ConformalCalibrationCollector:
    """
    Conformal Prediction 교정 데이터 수집기.

    다국어 코퍼스 평가 결과를 순회하면서, 각 변수 추출 결과에 대해
    신뢰도(confidence)와 정확 여부(is_correct)를 쌍으로 수집하고,
    ConformalThresholdAdjuster에 등록하여 적응적 임계값을 계산한다.
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self.dataset = CalibrationDataset()
        self.extractor = SituationVariableExtractor()
        self.threshold_manager = ConfidenceThresholdManager()
        self.adjuster = get_conformal_adjuster()
        self.adjuster.set_alpha(alpha)

    def _compute_confidence(
        self,
        binding: SituationBinding,
        text: str,
        language: str,
    ) -> float:
        """
        바인딩 결과에 대한 신뢰도 점수를 계산한다.

        신뢰도 = (인식된 변수 수 / 전체 변수 수) * 맥락 완전도 가중치
        """
        total_vars = len(VAR_TYPES)
        recognized = 0
        for vt in VAR_TYPES:
            mapping = {
                '시간': binding.시간, '장소': binding.장소,
                '행위자': binding.행위자, '목적': binding.목적,
                '수단': binding.수단, '조건': binding.조건,
                '결과': binding.결과,
            }
            if mapping.get(vt):
                recognized += 1

        var_ratio = recognized / max(total_vars, 1)

        # 간단한 맥락 완전도 추정 (추출된 변수 비율 기반)
        context_completeness = var_ratio

        # 신뢰도 = 변수 인식 비율 * 0.7 + 맥락 완전도 * 0.3
        confidence = var_ratio * 0.7 + context_completeness * 0.3
        return max(0.0, min(1.0, confidence))

    def _is_variable_correct(
        self,
        extracted: list[str],
        ground_truth: list[str],
    ) -> bool:
        """추출된 값이 정답과 일치하는지 확인한다."""
        if not ground_truth:
            return len(extracted) == 0
        if not extracted:
            return False
        # 하나라도 정답과 일치하면 정확
        ext_set = set(extracted)
        gt_set = set(ground_truth)
        return len(ext_set & gt_set) > 0

    def collect_from_corpus(self) -> CalibrationDataset:
        """
        다국어 코퍼스 전체에서 교정 데이터를 수집한다.

        각 (언어, 케이스, 변수 유형) 조합에 대해:
        1. 변수를 추출하고 신뢰도 계산
        2. 추출 결과가 정답과 일치하는지 확인
        3. CalibrationRecord 생성 및 저장
        4. ConformalThresholdAdjuster에 레코드 등록
        """
        for lang, test_cases in MULTILINGUAL_CORPUS.items():
            for case_idx, tc in enumerate(test_cases):
                case_id = f'{lang}_{case_idx:03d}'
                text = tc.text

                binding = self.extractor.bind_variables(text, language=lang)
                confidence = self._compute_confidence(binding, text, lang)

                for vt in VAR_TYPES:
                    mapping = {
                        '시간': binding.시간, '장소': binding.장소,
                        '행위자': binding.행위자, '목적': binding.목적,
                        '수단': binding.수단, '조건': binding.조건,
                        '결과': binding.결과,
                    }
                    extracted = list(mapping.get(vt, []))
                    ground_truth = tc.ground_truth.get(vt, [])

                    is_correct = self._is_variable_correct(extracted, ground_truth)

                    # 대표 추출 값 (정답이 있으면 첫 번째 정답, 없으면 첫 번째 추출값)
                    if ground_truth:
                        gt_val = ground_truth[0]
                    else:
                        gt_val = ''
                    ext_val = extracted[0] if extracted else ''

                    record = CalibrationRecord(
                        case_id=case_id,
                        language=lang,
                        variable_type=vt,
                        confidence=round(confidence, 4),
                        is_correct=is_correct,
                        module_name='변수_추출',
                        extracted_value=ext_val,
                        ground_truth_value=gt_val,
                    )

                    self.dataset.add_record(record)

                    # ConformalThresholdAdjuster에 등록
                    self.adjuster.add_calibration_record(
                        confidence=confidence,
                        is_correct=is_correct,
                        module_name=f'변수_추출_{vt}',
                    )

        return self.dataset

    def compute_adaptive_thresholds(self) -> dict:
        """
        수집된 교정 데이터로 적응적 임계값을 계산한다.

        Returns:
            dict: 모듈별 적응적 임계값 정보
        """
        results: dict = {}

        # 전체 데이터로 전역 임계값
        global_result = self.adjuster.compute_conformal_threshold()
        results['global'] = global_result

        # 변수 유형별 임계값
        for vt in VAR_TYPES:
            module_name = f'변수_추출_{vt}'
            result = self.adjuster.compute_conformal_threshold(module_name)
            results[vt] = result

        # 언어별 임계값
        for lang in ['ko', 'en', 'zh', 'ja', 'ru']:
            # 언어별 모듈은 없으므로, 해당 언어의 레코드만 필터링해 수동 계산
            lang_records = [r for r in self.dataset.records if r.language == lang]
            if lang_records:
                # 임시로 adjuster에 언어별 레코드만 추가해 계산
                temp_adjuster = ConformalThresholdAdjuster(alpha=self.alpha)
                for r in lang_records:
                    temp_adjuster.add_calibration_record(
                        confidence=r.confidence,
                        is_correct=r.is_correct,
                        module_name=f'lang_{lang}',
                    )
                results[f'lang_{lang}'] = temp_adjuster.compute_conformal_threshold(f'lang_{lang}')

        return results

    def get_calibration_stats(self) -> dict:
        """교정 데이터 통계를 반환한다."""
        stats = self.adjuster.get_calibration_stats()
        dataset_stats = {
            'total_records': self.dataset.total_records,
            'correct_count': self.dataset.correct_count,
            'accuracy': round(self.dataset.correct_count / max(self.dataset.total_records, 1), 4),
            'avg_confidence': round(self.dataset.avg_confidence, 4),
        }

        # 언어별 통계
        lang_stats: dict = {}
        for lang in ['ko', 'en', 'zh', 'ja', 'ru']:
            lang_records = [r for r in self.dataset.records if r.language == lang]
            if lang_records:
                correct = sum(1 for r in lang_records if r.is_correct)
                avg_conf = sum(r.confidence for r in lang_records) / len(lang_records)
                lang_stats[lang] = {
                    'records': len(lang_records),
                    'correct': correct,
                    'accuracy': round(correct / len(lang_records), 4),
                    'avg_confidence': round(avg_conf, 4),
                }

        # 변수 유형별 통계
        var_stats: dict = {}
        for vt in VAR_TYPES:
            var_records = [r for r in self.dataset.records if r.variable_type == vt]
            if var_records:
                correct = sum(1 for r in var_records if r.is_correct)
                avg_conf = sum(r.confidence for r in var_records) / len(var_records)
                var_stats[vt] = {
                    'records': len(var_records),
                    'correct': correct,
                    'accuracy': round(correct / len(var_records), 4),
                    'avg_confidence': round(avg_conf, 4),
                }

        return {
            'dataset': dataset_stats,
            'by_language': lang_stats,
            'by_variable_type': var_stats,
            'conformal': stats,
        }

    def save_dataset(self, filepath: str) -> None:
        """교정 데이터셋을 파일로 저장한다."""
        self.dataset.save(filepath)

    def load_dataset(self, filepath: str) -> None:
        """교정 데이터셋을 파일에서 로드한다."""
        self.dataset = CalibrationDataset.load(filepath)
        # adjuster에도 재등록
        self.adjuster.clear()
        for r in self.dataset.records:
            self.adjuster.add_calibration_record(
                confidence=r.confidence,
                is_correct=r.is_correct,
                module_name=f'변수_추출_{r.variable_type}',
            )

    def generate_report(self) -> str:
        """교정 데이터 수집 보고서를 생성한다."""
        stats = self.get_calibration_stats()
        thresholds = self.compute_adaptive_thresholds()

        lines = []
        lines.append('=' * 70)
        lines.append('Conformal Prediction 교정 데이터 수집 보고서')
        lines.append('=' * 70)
        lines.append('')
        lines.append('## 데이터셋 개요')
        ds = stats['dataset']
        lines.append(f'  총 레코드 수: {ds["total_records"]}')
        lines.append(f'  정확한 예측 수: {ds["correct_count"]}')
        lines.append(f'  전체 정확도: {ds["accuracy"]:.4f}')
        lines.append(f'  평균 신뢰도: {ds["avg_confidence"]:.4f}')
        lines.append('')
        lines.append('## 언어별 통계')
        lines.append(f'  {"언어":>6} | {"레코드":>7} | {"정확":>7} | {"정확도":>8} | {"평균신뢰도":>9}')
        lines.append('  ' + '-' * 45)
        for lang, s in stats['by_language'].items():
            lines.append(
                f'  {lang:>6} | {s["records"]:>7} | {s["correct"]:>7} | '
                f'{s["accuracy"]:>8.4f} | {s["avg_confidence"]:>9.4f}'
            )
        lines.append('')
        lines.append('## 변수 유형별 통계')
        lines.append(f'  {"변수":>8} | {"레코드":>7} | {"정확":>7} | {"정확도":>8} | {"평균신뢰도":>9}')
        lines.append('  ' + '-' + '-' * 45)
        for vt, s in stats['by_variable_type'].items():
            lines.append(
                f'  {vt:>8} | {s["records"]:>7} | {s["correct"]:>7} | '
                f'{s["accuracy"]:>8.4f} | {s["avg_confidence"]:>9.4f}'
            )
        lines.append('')
        lines.append('## Conformal Prediction 적응적 임계값')
        lines.append(f'  유의 수준(α): {self.alpha}')
        lines.append(f'  보장 커버리지: {1.0 - self.alpha:.2f}')
        lines.append('')
        lines.append(f'  {"모듈":>20} | {"임계값":>8} | {"커버리지":>8} | {"교정데이터":>9}')
        lines.append('  ' + '-' + '-' * 50)
        for key, result in thresholds.items():
            lines.append(
                f'  {key:>20} | {result["threshold"]:>8.4f} | '
                f'{result["coverage_rate"]:>8.2f} | {result["n_calibration"]:>9}'
            )
        lines.append('')
        lines.append('## 한계')
        lines.append('  - 신뢰도 계산은 휴리스틱 기반 (변수 인식 비율 + 맥락 완전도)')
        lines.append('  - 정답은 규칙 기반 자동 생성 (인간 주석 아님)')
        lines.append('  - 소규모 코퍼스로 교정 데이터가 제한적임')
        lines.append('')
        lines.append('=' * 70)
        return '\n'.join(lines)


def run_calibration_collection(alpha: float = 0.01, save_path: Optional[str] = None) -> ConformalCalibrationCollector:
    """
    교정 데이터 수집을 실행한다.

    Args:
        alpha: Conformal Prediction 유의 수준 (기본 0.05)
        save_path: 데이터셋 저장 경로 (None이면 저장하지 않음)

    Returns:
        ConformalCalibrationCollector 인스턴스
    """
    collector = ConformalCalibrationCollector(alpha=alpha)
    collector.collect_from_corpus()

    print(collector.generate_report())

    if save_path:
        collector.save_dataset(save_path)
        print(f'\n교정 데이터셋 저장: {save_path}')

    return collector


if __name__ == '__main__':
    run_calibration_collection(alpha=0.01)
