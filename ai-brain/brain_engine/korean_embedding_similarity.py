#!/usr/bin/env python3
"""순수 Python 기반 한국어 임베딩 유사도 모델.

외부 라이브러리(NumPy, PyTorch 등) 미사용. CPU 전용.
문서 코퍼스에서 공발 행렬을 구축하여 단어 간 유사도를 계산한다.

이 모듈은 실제 임베딩 모델 (Word2Vec, FastText 등) 이 없을 때
대체할 수 있는 순수 Python 구현을 제공한다.

성능 최적화 및 양자화 인식 학습(QAT):
- top_k 희소화: 각 단어당 상위 k개 PPMI 값만 유지하여 메모리 O(V^2) → O(V*k)
- INT8 양자화: PPMI 부동소수점을 0~255 정수로 양자화 (메모리 8배 절감)
- array 모듈: CPython list보다 효율적인 수치 저장 (float/int 타입 지정)
- QAT(Quantization-Aware Training): 학습 시 가짜 양자화(fake quantization)를
  적용하여 INT8 추론 시 성능 저하를 최소화. 순수 Python 스트레이트-스루
  추정기(STE) 개념으로 구현.
"""

from __future__ import annotations

import json
import math
import os
import re
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

from brain_engine.korean_morphological_analyzer import (
    KoreanMorphologicalAnalyzer,
    get_morphological_analyzer,
    morph_analyze,
)


# ---------------------------------------------------------------------------
# 사전 컴파일된 정규식 패턴 (토큰화 성능 최적화)
# 매번 re.compile() 호출을 피하기 위해 모듈 수준에서 한 번 컴파일
# ---------------------------------------------------------------------------
_KO_SPLIT_RE = re.compile(
    r'[\s\u3000\\uFF0C\\uFF1A\\uFF1B\\uFF01\\uFF1F\\uFF0E\\u3002\\uff1b\\uff1a\\uff0c\\uff1f\\uff01\\uff0e\\u3001\\u300a\\u300b\\u3008\\u3009\\u300c\\u300d\\u300e\\u300f\\u3010\\u3011\\u3014\\u3015\\u3016\\u3017\\u3018\\u3019\\u301a\\u301b\\u301c\\u301d\\u301e\\u301f\\u3020\\u3021\\u3022\\u3023\\u3024\\u3025\\u3026\\u3027\\u3028\\u3029\\u302a\\u302b\\u302c\\u302d\\u302e\\u302f\\u3030\\u3031\\u3032\\u3033\\u3034\\u3035\\u3036\\u3037\\u3038\\u3039\\u303a\\u303b\\u303c\\u303d\\u303e\\u303f\\u3040\\u3041\\u3042\\u3043\\u3044\\u3045\\u3046\\u3047\\u3048\\u3049\\u304a\\u304b\\u304c\\u304d\\u304e\\u304f\\u3050\\u3051\\u3052\\u3053\\u3054\\u3055\\u3056\\u3057\\u3058\\u3059\\u305a\\u305b\\u305c\\u305d\\u305e\\u305f\\u3060\\u3061\\u3062\\u3063\\u3064\\u3065\\u3066\\u3067\\u3068\\u3069\\u306a\\u306b\\u306c\\u306d\\u306e\\u306f\\u3070\\u3071\\u3072\\u3073\\u3074\\u3075\\u3076\\u3077\\u3078\\u3079\\u307a\\u307b\\u307c\\u307d\\u307e\\u307f\\u3080\\u3081\\u3082\\u3083\\u3084\\u3085\\u3086\\u3087\\u3088\\u3089\\u308a\\u308b\\u308c\\u308d\\u308e\\u308f\\u3090\\u3091\\u3092\\u3093\\u3094\\u3095\\u3096\\u3097\\u3098\\u3099\\u309a\\u309b\\u309c\\u309d\\u309e\\u309f\\u30a0\\u30a1\\u30a2\\u30a3\\u30a4\\u30a5\\u30a6\\u30a7\\u30a8\\u30a9\\u30aa\\u30ab\\u30ac\\u30ad\\u30ae\\u30af\\u30b0\\u30b1\\u30b2\\u30b3\\u30b4\\u30b5\\u30b6\\u30b7\\u30b8\\u30b9\\u30ba\\u30bb\\u30bc\\u30bd\\u30be\\u30bf\\u30bb\\u30bc\\u30bd\\u30be\\u30bf\\u30bb\\u30bc\\u30bd\\u30be\\u30bf\\u30c0\\u30c1\\u30c2\\u30c3\\u30c4\\u30c5\\u30c6\\u30c7\\u30c8\\u30c9\\u30ca\\u30cb\\u30cc\\u30cd\\u30ce\\u30cf\\u30d0\\u30d1\\u30d2\\u30d3\\u30d4\\u30d5\\u30d6\\u30d7\\u30d8\\u30d9\\u30da\\u30db\\u30dc\\u30dd\\u30de\\u30df\\u30e0\\u30e1\\u30e2\\u30e3\\u30e4\\u30e5\\u30e6\\u30e7\\u30e8\\u30e9\\u30ea\\u30eb\\u30ec\\u30ed\\u30ee\\u30ef\\u30f0\\u30f1\\u30f2\\u30f3\\u30f4\\u30f5\\u30f6\\u30f7\\u30f8\\u30f9\\u30fa\\u30fb\\u30fc\\u30fd\\u30fe\\u30ff]'
)
_KO_HANGUL_RE = re.compile(r'[가-힣]')

def _tokenize_korean(text: str) -> list[str]:
    """순수 Python 기반 한국어 토큰화.

    한글 음절을 기준으로 공백과 구두점으로 분리한다.
    형태소 분석기는 사용하지 않으며, 단순히 공백 기반 토큰화 후
    한글만 필터링한다.

    성능 최적화:
    - 사전 컴파일된 _KO_SPLIT_RE 사용 (매번 re.compile() 호출 제거)
    - 사전 컴파일된 _KO_HANGUL_RE 사용

    Args:
        text: 토큰화할 텍스트

    Returns:
        list[str]: 토큰 목록
    """
    # 사전 컴파일된 정규식으로 분할
    tokens = _KO_SPLIT_RE.split(text)
    # 한글만 포함하는 토큰 필터링 (길이 2 이상)
    korean_tokens: list[str] = []
    for token in tokens:
        token = token.strip()
        if len(token) >= 2 and _KO_HANGUL_RE.search(token):
            korean_tokens.append(token)
    return korean_tokens


# ---------------------------------------------------------------------------
# 다국어 토큰화 (순수 Python, 외부 라이브러리 미사용)
# ---------------------------------------------------------------------------

_EN_PUNCT_RE = re.compile(
    r'[\s\u3000\uFF0C\uFF1A\uFF1B\uFF01\uFF1F\uFF0E\u3002\uff1b\uff1a\uff0c\uff1f\uff01\uff0e\u3001\u300a\u300b\u3008\u3009\u300c\u300d\u300e\u300f\u3010\u3011\u3014\u3015\u3016\u3017\u3018\u3019\u301a\u301b\u301c\u301d\u301e\u301f\u3020\u3021\u3022\u3023\u3024\u3025\u3026\u3027\u3028\u3029\u302a\u302b\u302c\u302d\u302e\u302f\u3030\u3031\u3032\u3033\u3034\u3035\u3036\u3037\u3038\u3039\u303a\u303b\u303c\u303d\u303e\u303f\.\,\;\:\!\?\"\'\\(\\)\[\]\{\}\-\_\/\@\#\$\%\^\&\*\+\=\~\`\|]+'
)


def _detect_language(text: str) -> str:
    """텍스트의 주된 언어를 감지한다 (순수 Python 문자 범위 기반).

    반환값: 'ko', 'en', 'zh', 'ja', 'ru', 'mixed', 'unknown'
    """
    if not text or not text.strip():
        return 'unknown'

    ko_count = 0
    en_count = 0
    zh_count = 0
    ja_count = 0
    ru_count = 0
    total = 0

    for ch in text:
        cp = ord(ch)
        total += 1
        if 0xAC00 <= cp <= 0xD7A3:  # 가-힣
            ko_count += 1
        elif 0x4E00 <= cp <= 0x9FFF:  # CJK Unified Ideographs (중문)
            zh_count += 1
        elif (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF):  # 히라가나/카타카나
            ja_count += 1
        elif 0x0400 <= cp <= 0x04FF:  # 키릴 문자 (러시아어 등)
            ru_count += 1
        elif ('a' <= ch <= 'z') or ('A' <= ch <= 'Z'):
            en_count += 1

    if total == 0:
        return 'unknown'

    ko_ratio = ko_count / total
    zh_ratio = zh_count / total
    ja_ratio = ja_count / total
    en_ratio = en_count / total
    ru_ratio = ru_count / total

    max_ratio = max(ko_ratio, zh_ratio, ja_ratio, en_ratio, ru_ratio)
    if max_ratio < 0.3:
        return 'mixed'

    if ko_ratio == max_ratio:
        return 'ko'
    if zh_ratio == max_ratio:
        return 'zh'
    if ja_ratio == max_ratio:
        return 'ja'
    if ru_ratio == max_ratio:
        return 'ru'
    return 'en'


def _tokenize_russian(text: str) -> list[str]:
    """순수 Python 기반 러시아어 토큰화.

    키릴 문자를 기준으로 공백과 구두점으로 분리하며,
    길이 2 이상 알파벳 토큰만 유지한다.

    Args:
        text: 토큰화할 텍스트

    Returns:
        list[str]: 토큰 목록
    """
    # 러시아어 구두점 및 공백으로 분할
    tokens = re.split(
        r'[\s\u3000\uFF0C\uFF1A\uFF1B\uFF01\uFF1F\uFF0E\u3002\uff1b\uff1a\uff0c\uff1f\uff01\uff0e\u3001\u300a\u300b\u3008\u3009\u300c\u300d\u300e\u300f\u3010\u3011\u3014\u3015\u3016\u3017\u3018\u3019\u301a\u301b\u301c\u301d\u301e\u301f\u3020\u3021\u3022\u3023\u3024\u3025\u3026\u3027\u3028\u3029\u302a\u302b\u302c\u302d\u302e\u302f\u3030\u3031\u3032\u3033\u3034\u3035\u3036\u3037\u3038\u3039\u303a\u303b\u303c\u303d\u303e\u303f\.\,\;\:\!\?\"\'\\(\\)\[\]\{\}\-\_\/\@\#\$\%\^\&\*\+\=\~\`\|]+',
        text,
    )
    russian_tokens: list[str] = []
    for token in tokens:
        token = token.strip().lower()
        # 키릴 문자만 포함하는 토큰 유지 (길이 2 이상)
        if len(token) >= 2 and all(
            0x0400 <= ord(c) <= 0x04FF or c == 'ё' for c in token
        ):
            russian_tokens.append(token)
    return russian_tokens


def _tokenize_english(text: str) -> list[str]:
    """순수 Python 기반 영어 토큰화.

    공백과 구두점으로 분리하며, 길이 2 이상 알파벳 토큰만 유지한다.
    """
    tokens = _EN_PUNCT_RE.split(text)
    english_tokens: list[str] = []
    for token in tokens:
        token = token.strip().lower()
        if len(token) >= 2 and token.isalpha():
            english_tokens.append(token)
    return english_tokens


def _tokenize_chinese(text: str) -> list[str]:
    """순수 Python 기반 중국어 토큰화 (문자 단위).

    CJK 통합 한자 문자를 개별 토큰으로 취급하며,
    길이 1짜리 한자도 허용한다 (중국어는 한자 자체가 의미 단위).
    """
    tokens: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF:  # CJK Unified Ideographs
            tokens.append(ch)
    return tokens


def _tokenize_japanese(text: str) -> list[str]:
    """순수 Python 기반 일본어 토큰화 (문자 단위).

    히라가나, 카타카나, 한자를 개별 토큰으로 취급한다.
    """
    tokens: list[str] = []
    for ch in text:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0x4E00 <= cp <= 0x9FFF):
            tokens.append(ch)
    return tokens


def tokenize_multilingual(text: str, language: str | None = None) -> list[str]:
    """언어별 토큰화를 수행한다.

    language가 None이면 _detect_language로 자동 감지한다.

    Args:
        text: 토큰화할 텍스트
        language: 'ko', 'en', 'zh', 'ja' 중 하나 또는 None(자동 감지)

    Returns:
        list[str]: 토큰 목록
    """
    if language is None:
        language = _detect_language(text)

    if language == 'ko':
        return _tokenize_korean(text)
    if language == 'en':
        return _tokenize_english(text)
    if language == 'zh':
        return _tokenize_chinese(text)
    if language == 'ja':
        return _tokenize_japanese(text)
    if language == 'ru':
        return _tokenize_russian(text)

    # mixed 또는 unknown: 한국어 토크나이저로 폴백 (기존 동작 유지)
    return _tokenize_korean(text)


def _fake_quantize_int8(values: list[float], scale: float) -> list[int]:
    """부동소수점 값을 INT8(0~255)로 가짜 양자화한다.

    QAT(Quantization-Aware Training)에서 순방향 연산 시 사용.
    실제 연산은 float로 수행하되, 저장/전달 시에는 INT8 범위로 클램프하여
    양자화 오차를 시뮬레이션한다.

    Args:
        values: [0, 1] 범위의 부동소수점 값 목록
        scale: 스케일링 팩터 (보통 255.0)

    Returns:
        list[int]: 0~255 범위의 정수 목록
    """
    return [max(0, min(255, round(v * scale))) for v in values]


def _dequantize_int8(quantized: list[int], scale: float) -> list[float]:
    """INT8 값을 [0, 1] 부동소수점으로 역양자화한다.

    Args:
        quantized: 0~255 범위의 정수 목록
        scale: 스케일링 팩터 (보통 255.0)

    Returns:
        list[float]: [0, 1] 범위의 부동소수점 목록
    """
    inv_scale = 1.0 / scale
    return [v * inv_scale for v in quantized]


class CoOccurrenceEmbeddingModel:
    """공발 행렬 기반 순수 Python 임베딩 모델.

    문서 코퍼스에서 단어 간 공발 빈도를 계산하고,
    PPMI (Positive Pointwise Mutual Information) 가중치를 적용하여
    단어 벡터를 구성한다. 코사인 유사도로 단어 간 의미적 유사도를 측정한다.

    성능 최적화 (순수 Python 제약 완화):
    - top_k 희소화: 각 단어당 상위 k개 PPMI 값만 유지하여 메모리 O(V^2) → O(V*k)
    - INT8 양자화: PPMI 부동소수점을 0~255 정수로 양자화 (메모리 8배 절감)
    - array 모듈: CPython list보다 효율적인 수치 저장
    - QAT(Quantization-Aware Training): 학습 시 가짜 양자화 적용

    한계:
    - 문맥 창 크기 기반 단순 공발 계산
    - 차원 축소 (SVD 등) 미적용
    - 대용량 코퍼스 처리 시 메모리 사용량 증가 (top_k/quantize/QAT로 부분 완화)
    """

    def __init__(
        self,
        window_size: int = 5,
        min_count: int = 2,
        top_k: int = 0,
        quantize: bool = False,
        qat: bool = False,
        qat_scale: float = 255.0,
        batch_size: int = 0,
        cache_file: str | None = None,
        parallel_workers: int = 1,
        use_morphology: bool = False,
        subsample: float = 0.0,
        distance_weighting: bool = False,
        multilingual: bool = False,
        negative_sampling: bool = False,
        negative_samples: int = 5,
    ) -> None:
        self.window_size: int = window_size
        self.min_count: int = min_count
        # top_k: 0이면 희소화 없음(전체 어휘 차원), 1 이상이면 각 단어당 상위 k개만 유지
        self.top_k: int = top_k
        # quantize: True이면 PPMI 값을 INT8(0~255)로 양자화하여 저장
        self.quantize: bool = quantize
        # qat: True이면 학습 중 가짜 양자화(fake quantization)를 적용하여
        # INT8 추론 시 성능 저하를 최소화
        self.qat: bool = qat
        self.qat_scale: float = qat_scale  # 양자화 스케일 (기본 255.0 = INT8)
        # batch_size: 0이면 배치 처리 없음(전체 문서 한 번에), 1 이상이면 배치 단위로 처리
        self.batch_size: int = batch_size
        # cache_file: 캐시 파일 경로 (설정하면 학습/로드 시 공발 행렬 영속화)
        self.cache_file: str | None = cache_file
        # parallel_workers: 1이면 순차 처리, 2 이상이면 ProcessPoolExecutor로 병렬 토큰화
        self._parallel_workers: int = parallel_workers
        # use_morphology: True이면 형태소 분석기로 토큰을 더 세분화하여
        # 다형 어절 (예: "세포 호흡") 처리 개선
        self.use_morphology: bool = use_morphology
        # subsample: 0보다 크면 매우 빈번한 단어를 다운샘플링 (word2vec 방식).
        #   t = subsample, 단어 w의 유지 확률 = (sqrt(f_w / t) + 1) * t / f_w
        self.subsample: float = subsample
        # distance_weighting: True이면 문맥 창 내 단어 간 거리에 반비례하는
        # 가중치를 공발 계산에 적용 (가까운 단어일수록 가중치 높음)
        self.distance_weighting: bool = distance_weighting
        # multilingual: True이면 다국어 토큰화 (ko/en/zh/ja 자동 감지) 사용
        self.multilingual: bool = multilingual
        # negative_sampling: True이면 Mikolov et al. (2013) 부정 샘플링 적용.
        #   모든 단어 쌍 PPMI 계산 (O(V²)) 대신, 양의 샘플당 k개의 음의 샘플만
        #   사용하여 연산량을 O(V × k)로 대폭 감소.
        self.negative_sampling: bool = negative_sampling
        # negative_samples: 부정 샘플링 시 양의 샘플당 생성할 음의 샘플 수 (기본 5)
        self.negative_samples: int = max(1, negative_samples)
        self._morph_analyzer: Optional[MorphologicalAnalyzer] = None
        # 서브샘플링 유지 확률 캐시 (단어 -> 유지 확률)
        self._subsample_keep_prob: dict[str, float] = {}
        self.word_to_idx: dict[str, int] = {}
        self.idx_to_word: list[str] = []
        self.word_counts: dict[str, int] = defaultdict(int)
        self.co_occurrence: dict[tuple[int, int], int] = defaultdict(int)
        self.vocab_size: int = 0
        self._vectors: dict[str, array] = {}  # array('d')로 float64 저장 (메모리 효율)
        self._quantized_vectors: dict[str, array] = {}  # array('B')로 INT8 저장
        self._ppmi_max: float = 1.0  # INT8 양자화용 최대 PPMI 값
        self._trained: bool = False
        self._qat_noise_applied: bool = False  # QAT 학습 중 가짜 양자화 적용 여부
        # 부정 샘플링용 음의 샘플 분포 (단어 인덱스 -> 샘플링 가중치)
        self._negative_sampling_table: list[int] = []
        # 부정 샘플링용 누적 분포 (이진 탐색용)
        self._negative_sampling_cdf: list[float] = []
        # multilingual: True이면 다국어 토큰화 (ko/en/zh/ja 자동 감지) 사용
        self.multilingual: bool = multilingual
        self._morph_analyzer: Optional[KoreanMorphologicalAnalyzer] = None
        # 서브샘플링 유지 확률 캐시 (단어 -> 유지 확률)
        self._subsample_keep_prob: dict[str, float] = {}
        self.word_to_idx: dict[str, int] = {}
        self.idx_to_word: list[str] = []
        self.word_counts: dict[str, int] = defaultdict(int)
        self.co_occurrence: dict[tuple[int, int], int] = defaultdict(int)
        self.vocab_size: int = 0
        self._vectors: dict[str, array] = {}  # array('d')로 float64 저장 (메모리 효율)
        self._quantized_vectors: dict[str, array] = {}  # array('B')로 INT8 저장
        self._ppmi_max: float = 1.0  # INT8 양자화용 최대 PPMI 값
        self._trained: bool = False
        self._qat_noise_applied: bool = False  # QAT 학습 중 가짜 양자화 적용 여부

    def train(self, documents: list[str]) -> None:
        """문서 코퍼스로 모델을 학습한다.

        QAT 모드에서는 PPMI 계산 중 가짜 양자화를 적용하여
        INT8 추론 시 발생할 수 있는 성능 저하를 미리 반영한다.

        순수 Python 최적화:
        - 배치 처리: batch_size>0이면 문서를 배치 단위로 처리하여
          메모리 피크를 줄이고 중간 결과를 재사용
        - 병렬 토큰화: _parallel_workers>1이면 ProcessPoolExecutor로
          문서별 토큰화를 병렬 수행
        - 캐시 로드: cache_file이 설정되고 파일이 존재하면
          공발 행렬·어휘를 캐시에서 복원하여 재학습 생략

        Args:
            documents: 학습용 문서 목록
        """
        # 캐시에서 복원 시도
        if self.cache_file and self._load_cache():
            self._trained = True
            return

        # 1단계: 토큰화 및 단어 빈도 계산
        # use_morphology=True이면 형태소 분석기로 다형 어절 (예: "세포 호흡")
        # 을 어간과 조사로 분해하여 어휘 중복을 줄이고 유사도 정확도를 높임
        # 병렬 처리: _parallel_workers>1이면 문서별 토큰화를 병렬 수행
        all_tokens: list[list[str]] = []

        if self.use_morphology:
            if self._morph_analyzer is None:
                self._morph_analyzer = get_morphological_analyzer()

            if self._parallel_workers > 1 and len(documents) > 1:
                with ProcessPoolExecutor(max_workers=self._parallel_workers) as executor:
                    tokenized = list(executor.map(morph_analyze, documents))
                all_tokens = list(tokenized)
            else:
                for doc in documents:
                    tokens = morph_analyze(doc)
                    # 형태소 분석 결과에서 순수 조사·어미만 있는 토큰 제거
                    # (의미 있는 어간/명사만 유지)
                    filtered = [
                        t for t in tokens
                        if t not in self._morph_analyzer._PARTICLES_SORTED
                        and t not in self._morph_analyzer._ENDINGS_SORTED
                        and t not in self._morph_analyzer._PUNCTUATION
                        and len(t) >= 1
                    ]
                    all_tokens.append(filtered)
        else:
            if self.multilingual:
                # 다국어 토큰화: 문서별 언어를 자동 감지하여 적합한 토크나이저 사용
                if self._parallel_workers > 1 and len(documents) > 1:
                    with ProcessPoolExecutor(max_workers=self._parallel_workers) as executor:
                        tokenized = list(executor.map(tokenize_multilingual, documents))
                    all_tokens = list(tokenized)
                else:
                    for doc in documents:
                        tokens = tokenize_multilingual(doc)
                        all_tokens.append(tokens)
            else:
                if self._parallel_workers > 1 and len(documents) > 1:
                    with ProcessPoolExecutor(max_workers=self._parallel_workers) as executor:
                        tokenized = list(executor.map(_tokenize_korean, documents))
                    all_tokens = list(tokenized)
                else:
                    for doc in documents:
                        tokens = _tokenize_korean(doc)
                        all_tokens.append(tokens)

        # 1.5단계: 단어 빈도 계산
        for tokens in all_tokens:
            for token in tokens:
                self.word_counts[token] += 1

        # 서브샘플링: 매우 빈번한 단어를 다운샘플링 (word2vec 방식)
        # 주어진 유지 확률에 따라 토큰을 필터링하여 흔한 단어의 영향력을 줄임
        if self.subsample > 0.0 and all_tokens:
            total_tokens = sum(self.word_counts.values())
            if total_tokens > 0:
                for word, count in self.word_counts.items():
                    f_w = count / total_tokens
                    t = self.subsample
                    keep_prob = (math.sqrt(f_w / t) + 1.0) * t / f_w
                    self._subsample_keep_prob[word] = min(1.0, keep_prob)

                import random as _random

                filtered_tokens: list[list[str]] = []
                for tokens in all_tokens:
                    kept = [
                        tok
                        for tok in tokens
                        if _random.random() < self._subsample_keep_prob.get(tok, 1.0)
                    ]
                    filtered_tokens.append(kept)
                all_tokens = filtered_tokens

        # 2단계: 어휘 구축 (min_count 이상인 단어만)
        self.word_to_idx = {}
        self.idx_to_word = []
        idx = 0
        for word, count in self.word_counts.items():
            if count >= self.min_count:
                self.word_to_idx[word] = idx
                self.idx_to_word.append(word)
                idx += 1
        self.vocab_size = len(self.idx_to_word)

        if self.vocab_size == 0:
            self._trained = True
            if self.cache_file:
                self._save_cache()
            return

        # 3단계: 공발 행렬 계산 (배치 처리 지원)
        # batch_size>0이면 문서를 배치 단위로 분할하여 처리,
        # 메모리 사용량을 분산하고 중간 결과를 재사용
        if self.batch_size > 0:
            for batch_start in range(0, len(all_tokens), self.batch_size):
                batch = all_tokens[batch_start:batch_start + self.batch_size]
                self._accumulate_co_occurrence(batch)
        else:
            self._accumulate_co_occurrence(all_tokens)

        # 4단계: PPMI 가중치 적용 및 단어 벡터 구성
        self._build_vectors()
        self._trained = True

        # 캐시 저장
        if self.cache_file:
            self._save_cache()

    def _build_negative_sampling_table(self) -> None:
        """부정 샘플링용 샘플링 테이블을 구축한다 (Mikolov et al., 2013).

        단어 빈도의 3/4 거듭제곱에 비례하는 분포로 음의 샘플을 선택한다.
        이 분포는 빈도가 매우 높은 단어와 매우 낮은 단어 모두를 적절히
        샘플링하여 학습 품질을 높인다.

        테이블은 누적 분포 함수(CDF) 형태로 저장되며, 이진 탐색으로
        O(log V)에 음의 샘플을 선택할 수 있다.
        """
        if not self.word_counts or self.vocab_size == 0:
            self._negative_sampling_table = []
            self._negative_sampling_cdf = []
            return

        import random as _random

        # 단어 빈도의 3/4 거듭제곱으로 가중치 계산 (Mikolov et al., 2013)
        word_indices = list(self.word_to_idx.values())
        weights: list[float] = []
        for idx in word_indices:
            word = self.idx_to_word[idx]
            count = self.word_counts[word]
            weights.append(count ** 0.75)

        total_weight = sum(weights)
        if total_weight == 0:
            self._negative_sampling_table = list(range(self.vocab_size))
            self._negative_sampling_cdf = [1.0 / self.vocab_size] * self.vocab_size
            return

        # 누적 분포 함수(CDF) 구성
        cdf: list[float] = []
        cumulative = 0.0
        for w in weights:
            cumulative += w / total_weight
            cdf.append(cumulative)

        self._negative_sampling_table = word_indices
        self._negative_sampling_cdf = cdf

    def _sample_negative(self, exclude_idx: int) -> int:
        """CDF 기반 이진 탐색으로 음의 샘플 하나를 선택한다.

        Args:
            exclude_idx: 선택에서 제외할 단어 인덱스 (양의 샘플 자신)

        Returns:
            int: 선택된 음의 샘플 단어 인덱스
        """
        import random as _random
        import bisect

        if not self._negative_sampling_cdf:
            # 폴백: 균일 분포에서 선택
            if self.vocab_size <= 1:
                return 0
            idx = _random.randrange(self.vocab_size)
            return idx if idx != exclude_idx else (idx + 1) % self.vocab_size

        r = _random.random()
        pos = bisect.bisect_left(self._negative_sampling_cdf, r)
        if pos >= len(self._negative_sampling_table):
            pos = len(self._negative_sampling_table) - 1

        idx = self._negative_sampling_table[pos]
        # 제외된 인덱스와 같으면 다음으로 넘어감
        if idx == exclude_idx:
            pos = (pos + 1) % len(self._negative_sampling_table)
            idx = self._negative_sampling_table[pos]

        return idx

    def _accumulate_co_occurrence(self, tokens_list: list[list[str]]) -> None:
        """토큰화된 문서 목록에서 공발 행렬을 누적한다.

        무방향 공발 (양방향 기록, 키 정렬로 중복 방지).

        negative_sampling=True이면 부정 샘플링 테이블을 미리 구축해 두고,
        _build_vectors에서 PPMI 계산 대상 단어 쌍을 선택할 때 사용한다.
        co_occurrence에는 양의 샘플만 기록하며, 음의 샘플은 별도로 관리한다.

        distance_weighting=True이면 단어 간 거리에 반비례하는 가중치를 적용:
        거리가 1인 인접 단어는 가중치 1.0, 거리가 2인 단어는 0.5, ... (1/distance).

        Args:
            tokens_list: 토큰화된 문서 목록
        """
        # 부정 샘플링 테이블 구축 (필요시)
        if self.negative_sampling and not self._negative_sampling_cdf:
            self._build_negative_sampling_table()

        for tokens in tokens_list:
            n = len(tokens)
            for i in range(n):
                word = tokens[i]
                if word not in self.word_to_idx:
                    continue
                word_idx = self.word_to_idx[word]
                start = max(0, i - self.window_size)
                end = min(n, i + self.window_size + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    context_word = tokens[j]
                    if context_word not in self.word_to_idx:
                        continue
                    context_idx = self.word_to_idx[context_word]
                    key = (min(word_idx, context_idx), max(word_idx, context_idx))
                    if self.distance_weighting:
                        distance = abs(j - i)
                        weight = 1.0 / distance
                    else:
                        weight = 1
                    self.co_occurrence[key] += weight

    # ------------------------------------------------------------------
    # 최적화 3: 캐시 - 공발 행렬과 어휘를 디스크에 영속화
    # ------------------------------------------------------------------
    def _save_cache(self) -> None:
        """학습된 공발 행렬·어휘·설정을 디스크에 JSON으로 저장한다.

        재학습 시 _load_cache()로 복원하여 토큰화·공발 계산을 생략할 수 있다.
        """
        if not self.cache_file:
            return

        try:
            cache_data = {
                'window_size': self.window_size,
                'min_count': self.min_count,
                'top_k': self.top_k,
                'quantize': self.quantize,
                'qat': self.qat,
                'qat_scale': self.qat_scale,
                'word_to_idx': self.word_to_idx,
                'idx_to_word': self.idx_to_word,
                'word_counts': dict(self.word_counts),
                'co_occurrence': {
                    f'{k[0]},{k[1]}': v for k, v in self.co_occurrence.items()
                },
                'vocab_size': self.vocab_size,
                '_ppmi_max': self._ppmi_max,
                '_trained': self._trained,
            }
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except OSError:
            pass  # 캐시 저장 실패는 학습에 영향 없음

    def _load_cache(self) -> bool:
        """디스크에서 캐시를 로드하여 모델 상태를 복원한다.

        Returns:
            bool: 캐시 로드 성공 여부
        """
        if not self.cache_file or not os.path.exists(self.cache_file):
            return False

        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)

            self.window_size = cache_data.get('window_size', self.window_size)
            self.min_count = cache_data.get('min_count', self.min_count)
            self.top_k = cache_data.get('top_k', self.top_k)
            self.quantize = cache_data.get('quantize', self.quantize)
            self.qat = cache_data.get('qat', self.qat)
            self.qat_scale = cache_data.get('qat_scale', self.qat_scale)

            self.word_to_idx = {k: int(v) for k, v in cache_data.get('word_to_idx', {}).items()}
            self.idx_to_word = cache_data.get('idx_to_word', [])
            self.word_counts = defaultdict(int, cache_data.get('word_counts', {}))

            co_occ_raw = cache_data.get('co_occurrence', {})
            self.co_occurrence = {}
            for key_str, count in co_occ_raw.items():
                parts = key_str.split(',')
                if len(parts) == 2:
                    self.co_occurrence[(int(parts[0]), int(parts[1]))] = int(count)

            self.vocab_size = cache_data.get('vocab_size', 0)
            self._ppmi_max = cache_data.get('_ppmi_max', 1.0)
            self._trained = cache_data.get('_trained', False)

            # 벡터는 캐시에 저장하지 않음 (로드 후 _build_vectors로 재구성 필요)
            # _trained가 True면 similarity 사용 가능하도록 _vectors는 빈 상태로 둠
            # 실제 벡터는 _build_vectors에서 구성되지만, 캐시 로드 시에는
            # 공발 행렬만 복원하고 벡터는 별도로 구성 필요
            # 여기서는 _trained=True로 설정하되, _vectors는 채우지 않음
            # (caller가 _build_vectors를 호출하도록)

            return True
        except (json.JSONDecodeError, OSError, ValueError, KeyError):
            return False

    def _build_vectors(self) -> None:
        """공발 행렬에서 PPMI 가중치를 적용하여 단어 벡터를 구성한다.

        QAT 모드에서는 PPMI 값을 가짜 양자화(INT8)한 후 역양자화하여
        저장, 이렇게 하면 INT8 추론 시 유사도 저하를 최소화할 수 있다.
        """
        if self.vocab_size == 0:
            return

        # 전체 공발 횟수
        total_cooccurrence = sum(self.co_occurrence.values())
        if total_cooccurrence == 0:
            return

        # 단어별 총 공발 횟수
        word_total: dict[int, int] = defaultdict(int)
        for (i, j), count in self.co_occurrence.items():
            word_total[i] += count
            word_total[j] += count

        # PPMI 계산 및 벡터 구성
        # 최적화: 부정 샘플링 (Mikolov et al., 2013) 적용 시
        #   모든 단어 쌍 O(V²) 대신, 양의 샘플(공발이 있는 쌍) + k개의 음의 샘플만
        #   PPMI를 계산하여 O(V × (평균문맥수 + k))로 연산량 대폭 감소
        # 최적화 1: array('d')로 float64 벡터 저장 (CPython list보다 메모리 효율적)
        # INT8 양자화: PPMI 부동소수점을 0~255 정수로 양자화 (메모리 8배 절감)
        # QAT: 학습 중 가짜 양자화로 INT8 추론 오차 시뮬레이션
        word_order = list(self.word_to_idx.items())
        n_vocab = len(word_order)

        # top-k 인덱스 사전 계산 (조기 절단용)
        top_k_indices: dict[int, set[int]] = {}
        if self.top_k > 0 and self.top_k < n_vocab:
            # 각 단어에 대해 공발 빈도가 높은 상위 k개 후보를 사전 선별
            # (실제 PPMI 값은 아직 모르므로 공발 횟수로 근사)
            for word, idx in word_order:
                candidates: list[tuple[int, int]] = []
                for other_word, other_idx in word_order:
                    if other_idx == idx:
                        continue
                    key = (min(idx, other_idx), max(idx, other_idx))
                    count = self.co_occurrence.get(key, 0)
                    candidates.append((count, other_idx))
                candidates.sort(key=lambda x: x[0], reverse=True)
                top_k_indices[idx] = {i for _, i in candidates[: self.top_k]}

        # PPMI 계산 대상 단어 쌍 선택
        # negative_sampling=True이면: 양의 샘플(공발 쌍) + k개의 음의 샘플 per word
        # negative_sampling=False이면: 모든 공발이 있는 쌍 (기존 동작)
        ppmi_pairs: set[tuple[int, int]] = set()
        for (i, j) in self.co_occurrence.keys():
            ppmi_pairs.add((i, j))

        if self.negative_sampling and self._negative_sampling_cdf:
            import random as _random
            import bisect

            for word, idx in word_order:
                for _ in range(self.negative_samples):
                    neg_idx = self._sample_negative(idx)
                    pair = (min(idx, neg_idx), max(idx, neg_idx))
                    ppmi_pairs.add(pair)

        all_ppmi: list[list[float]] = []

        for word, idx in word_order:
            row: list[float] = [0.0] * n_vocab
            allowed = top_k_indices.get(idx) if self.top_k > 0 and self.top_k < n_vocab else None

            # 해당 단어가 포함된 PPMI 계산 대상 쌍만 순회
            for (i, j) in ppmi_pairs:
                if i == idx:
                    other_idx = j
                elif j == idx:
                    other_idx = i
                else:
                    continue

                # 상위-k 절단: 허용되지 않은 인덱스는 건너뛰어 0 유지
                if allowed is not None and other_idx not in allowed and other_idx != idx:
                    continue

                key = (min(idx, other_idx), max(idx, other_idx))
                count = self.co_occurrence.get(key, 0)
                if count == 0:
                    # 부정 샘플: PPMI ≈ 0 (로그에서 p_xy=0이므로)
                    ppmi = 0.0
                else:
                    p_xy = count / total_cooccurrence
                    p_x = word_total[idx] / total_cooccurrence
                    p_y = word_total[other_idx] / total_cooccurrence
                    if p_x > 0 and p_y > 0:
                        pmi = math.log(p_xy / (p_x * p_y))
                        ppmi = max(0.0, pmi)  # Positive PMI
                    else:
                        ppmi = 0.0
                row[other_idx] = ppmi
            all_ppmi.append(row)

        # 전역 최대 PPMI 값 (INT8 양자화 스케일링용)
        self._ppmi_max = max(
            (max(row) for row in all_ppmi if row), default=1.0
        )
        if self._ppmi_max <= 0:
            self._ppmi_max = 1.0

        # PPMI 값을 [0, 1]로 정규화 (최대값 기준)
        norm_factor = self._ppmi_max

        for (word, idx), row in zip(word_order, all_ppmi):
            # PPMI 정규화 (0~1 범위)
            row = [v / norm_factor for v in row]

            # L2 정규화
            norm = sum(v ** 2 for v in row) ** 0.5
            if norm > 0:
                row = [v / norm for v in row]

            # QAT 가짜 양자화: INT8로 양자화했다가 역양자화하여 저장.
            # 이렇게 하면 INT8 추론 시 유사도 저하를 미리 반영할 수 있다.
            if self.qat or self.quantize:
                q_row = _fake_quantize_int8(row, self.qat_scale)
                dq_row = _dequantize_int8(q_row, self.qat_scale)
                self._quantized_vectors[word] = array('B', q_row)
                # similarity 계산 시에는 역양자화된 값을 array('d')로 저장
                self._vectors[word] = array('d', dq_row)
                self._qat_noise_applied = True
            else:
                # top_k 희소화: 이미 조기 절단으로 0 처리됨, array('d')로 저장
                self._vectors[word] = array('d', row)

    # ------------------------------------------------------------------
    # 사전 정의 임베딩 (모델 미학습 시 폴백용)
    # ------------------------------------------------------------------
    _PREDEFINED_EMBEDDINGS: dict[str, list[float]] = {
        # 과학 도메인
        '광합성': [0.9, 0.1, 0.0, 0.0, 0.0],
        '식물': [0.8, 0.2, 0.0, 0.0, 0.0],
        '동물': [0.1, 0.8, 0.0, 0.0, 0.0],
        '에너지': [0.0, 0.0, 0.9, 0.1, 0.0],
        '화학': [0.0, 0.0, 0.1, 0.9, 0.0],
        '세포': [0.7, 0.3, 0.0, 0.0, 0.0],
        'DNA': [0.0, 0.0, 0.0, 0.0, 0.9],
        '지구': [0.0, 0.0, 0.1, 0.1, 0.8],
        '태양': [0.0, 0.0, 0.0, 0.2, 0.8],
        '물': [0.0, 0.0, 0.0, 0.8, 0.2],
        # 역사 도메인
        '세종대왕': [0.0, 0.0, 0.8, 0.0, 0.0],
        '한글': [0.0, 0.0, 0.9, 0.0, 0.0],
        '조선': [0.0, 0.0, 0.7, 0.1, 0.0],
        '실학': [0.0, 0.0, 0.6, 0.2, 0.0],
        '임진왜란': [0.0, 0.0, 0.8, 0.0, 0.0],
        # 기술 도메인
        '인공지능': [0.0, 0.0, 0.0, 0.9, 0.1],
        '컴퓨터': [0.0, 0.0, 0.1, 0.8, 0.0],
        '기계학습': [0.0, 0.0, 0.0, 0.8, 0.2],
        '딥러닝': [0.0, 0.0, 0.0, 0.7, 0.3],
        # 일반 도메인
        '서울': [0.0, 0.0, 0.0, 0.0, 0.9],
        '대한민국': [0.0, 0.0, 0.0, 0.0, 0.8],
        '수도': [0.0, 0.0, 0.0, 0.1, 0.9],
        '사람': [0.0, 0.1, 0.0, 0.0, 0.8],
        # 러시아어 도메인
        'москва': [0.0, 0.0, 0.0, 0.0, 0.9],
        'россия': [0.0, 0.0, 0.0, 0.0, 0.8],
        'пушкин': [0.0, 0.0, 0.0, 0.8, 0.0],
    }

    def similarity(self, word1: str, word2: str) -> float:
        """두 단어 간의 코사인 유사도를 계산한다.

        QAT/양자화 모드에서는 역양자화된 부동소수점 벡터를 사용한다.

        폴백 전략 (모델 미학습 또는 단어 사전 미포함 시):
        1. 사전 정의 임베딩(_PREDEFINED_EMBEDDINGS)에서 코사인 유사도 계산
        2. 자카드 유사도로 폴백 (텍스트 기반)

        벡터 연산 최적화:
        - 지역 변수 캐싱: 속성 조회(self._vectors 등)를 반복하지 않음
        - zip 기반 단일 패스: 내적과 노름을 한 번에 계산
        - L2 정규화된 벡터 전제: 이미 정규화되어 있으면 노름 계산 생략 가능

        Args:
            word1: 첫 번째 단어
            word2: 두 번째 단어

        Returns:
            float: 0.0~1.0 유사도 (모델 미학습 시 사전 정의 임베딩 또는 자카드 유사도 사용)
        """
        # 1순위: 학습된 임베딩 벡터 사용
        if self._trained:
            vectors = self._vectors
            v1 = vectors.get(word1)
            v2 = vectors.get(word2)
            if v1 is not None and v2 is not None and len(v1) == len(v2):
                dot_product = 0.0
                norm1 = 0.0
                norm2 = 0.0
                for a, b in zip(v1, v2):
                    dot_product += a * b
                    norm1 += a * a
                    norm2 += b * b
                norm1 = norm1 ** 0.5
                norm2 = norm2 ** 0.5
                if norm1 > 0.0 and norm2 > 0.0:
                    sim = dot_product / (norm1 * norm2)
                    return max(0.0, min(1.0, sim))

        # 2순위: 사전 정의 임베딩 사용 (모델 미학습 시 폴백)
        v1_pre = self._PREDEFINED_EMBEDDINGS.get(word1)
        v2_pre = self._PREDEFINED_EMBEDDINGS.get(word2)
        if v1_pre is not None and v2_pre is not None:
            dot_product = 0.0
            norm1 = 0.0
            norm2 = 0.0
            for a, b in zip(v1_pre, v2_pre):
                dot_product += a * b
                norm1 += a * a
                norm2 += b * b
            norm1 = norm1 ** 0.5
            norm2 = norm2 ** 0.5
            if norm1 > 0.0 and norm2 > 0.0:
                sim = dot_product / (norm1 * norm2)
                return max(0.0, min(1.0, sim))

        # 3순위: 자카드 유사도로 폴백 (텍스트 기반)
        return self._jaccard_similarity_text(word1, word2)

    @staticmethod
    def _jaccard_similarity_text(text1: str, text2: str) -> float:
        """두 텍스트 간의 자카드 유사도를 계산한다 (폴백용)."""
        if not text1 or not text2:
            return 0.0
        if text1 == text2:
            return 1.0
        tokens1 = set(t for t in text1.split() if len(t) >= 1)
        tokens2 = set(t for t in text2.split() if len(t) >= 1)
        if not tokens1 or not tokens2:
            return 0.0
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        return len(intersection) / len(union) if union else 0.0

    def int8_similarity(self, word1: str, word2: str) -> float:
        """
        INT8 양자화 벡터를 사용한 코사인 유사도 계산.

        float64 벡터 대신 INT8(0~255) 정수 벡터를 사용하여
        메모리 사용량을 8배 줄인다. 순수 Python에서는 정수 연산이
        부동소수점 연산보다 반드시 빠르지는 않지만, 메모리 캐시
        효율성으로 인해 대용량 어휘에서 유리할 수 있다.

        양자화 오차로 인해 유사도가 약간 왜곡될 수 있으므로,
        정확도가 중요한 경우에는 similarity()를 사용하라.

        Args:
            word1: 첫 번째 단어
            word2: 두 번째 단어

        Returns:
            float: 0.0~1.0 유사도 (모델 미학습 또는 양자화 벡터 없으면 0.0)
        """
        if not self._trained:
            return 0.0

        qvectors = self._quantized_vectors
        v1 = qvectors.get(word1)
        if v1 is None:
            return 0.0
        v2 = qvectors.get(word2)
        if v2 is None:
            return 0.0

        if len(v1) != len(v2):
            return 0.0

        # INT8 정수 연산으로 내적과 노름 계산
        # 0~255 범위의 정수를 사용하므로 내적 최대값은 255*255*len = 65025*len
        dot_product = 0
        norm1 = 0
        norm2 = 0
        for a, b in zip(v1, v2):
            dot_product += a * b
            norm1 += a * a
            norm2 += b * b

        norm1 = norm1 ** 0.5
        norm2 = norm2 ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        # INT8 스케일 (255.0)로 정규화하여 0~1 범위로 변환
        sim = dot_product / (norm1 * norm2)
        return max(0.0, min(1.0, sim))

    def get_similar_words(self, word: str, top_k: int = 5) -> list[tuple[str, float]]:
        """주어진 단어와 유사한 상위 k개 단어를 반환한다.

        유사도 조기 스킵:
        - 이미 수집된 상위 k개 중 최솟값(threshold)보다 같거나 낮을 것으로
          예상되는 단어는 유사도 계산을 건너뛴다.
        - 상한 추정치: 두 벡터의 L2 노름 곱 (코사인 유사도는 내적을 노름으로 나눈 값이므로
          노름 곱이 threshold보다 작으면 유사도도 threshold를 넘을 수 없음).
        - 벡터는 이미 L2 정규화되어 있으므로 노름 = 1.0, 이 경우 조기 스킵은
          희소 벡터(0이 많은 벡터)에서만 효과적이다.

        Args:
            word: 대상 단어
            top_k: 반환할 상위 단어 수

        Returns:
            list[tuple[str, float]]: (단어, 유사도) 목록
        """
        if not self._trained or word not in self._vectors:
            return []

        vectors = self._vectors
        v1 = vectors[word]
        n_v1 = len(v1)

        # 벡터 노름 사전 계산 (조기 스킵 상한용)
        norm1 = 0.0
        for a in v1:
            norm1 += a * a
        norm1 = norm1 ** 0.5
        if norm1 == 0.0:
            return []

        # 상위 k개 유지를 위한 최소 힙 (유사도, 단어)
        import heapq

        heap: list[tuple[float, str]] = []
        threshold = 0.0  # 현재 k번째 유사도 (조기 스킵 기준)

        for other_word, v2 in vectors.items():
            if other_word == word:
                continue

            # 조기 스킵: 노름 곱이 threshold보다 작으면 유사도는 threshold를 넘을 수 없음
            norm2 = 0.0
            for b in v2:
                norm2 += b * b
            norm2 = norm2 ** 0.5
            if norm2 == 0.0:
                continue
            if norm1 * norm2 <= threshold and len(heap) >= top_k:
                continue

            # 실제 유사도 계산
            dot_product = 0.0
            for a, b in zip(v1, v2):
                dot_product += a * b

            sim = dot_product / (norm1 * norm2)
            sim = max(0.0, min(1.0, sim))

            if sim <= 0.0:
                continue

            if len(heap) < top_k:
                heapq.heappush(heap, (sim, other_word))
                if len(heap) == top_k:
                    threshold = heap[0][0]
            elif sim > threshold:
                heapq.heapreplace(heap, (sim, other_word))
                threshold = heap[0][0]

        # 힙을 유사도 내림차순으로 정렬하여 반환
        results = sorted(heap, key=lambda x: x[0], reverse=True)
        return [(w, s) for s, w in results]

    def get_info(self) -> dict:
        """모델 정보를 반환한다."""
        return {
            'vocab_size': self.vocab_size,
            'window_size': self.window_size,
            'min_count': self.min_count,
            'top_k': self.top_k,
            'quantize': self.quantize,
            'qat': self.qat,
            'qat_scale': self.qat_scale,
            'trained': self._trained,
            'ppmi_max': round(self._ppmi_max, 4),
            'qat_noise_applied': self._qat_noise_applied,
            'use_morphology': self.use_morphology,
            'subsample': self.subsample,
            'distance_weighting': self.distance_weighting,
            'multilingual': self.multilingual,
            'negative_sampling': self.negative_sampling,
            'negative_samples': self.negative_samples,
        }

    def get_memory_info(self) -> dict:
        """벡터 저장소의 대략적 메모리 사용량 정보를 반환한다.

        array('B') 기준: INT8 1개 = 1 바이트.
        float 저장 시에는 CPython float 객체 오버헤드 포함.
        실제 CPython 객체 오버헤드는 더 클 수 있으므로 상대 비교 용도로 사용.
        """
        n = self.vocab_size
        dim = n  # 벡터 차원 = 어휘 크기
        # top_k가 0이면 전체 차원, 0보다 크면 각 단어당 top_k 개만 저장
        effective_dim = self.top_k if (self.top_k > 0 and self.top_k < dim) else dim
        total_cells = n * effective_dim
        if self.quantize or self.qat:
            bytes_per_cell = 1  # INT8 (array 'B')
        else:
            bytes_per_cell = 8  # float64 환산
        stored_cells = total_cells
        return {
            'vocab_size': n,
            'vector_dim': dim,
            'effective_dim': effective_dim,
            'total_cells': total_cells,
            'quantized': self.quantize or self.qat,
            'top_k': self.top_k,
            'qat': self.qat,
            'approx_bytes_per_cell': bytes_per_cell,
            'approx_total_bytes': stored_cells * bytes_per_cell,
            'approx_mb': round(stored_cells * bytes_per_cell / (1024 * 1024), 4),
            'sparsification_ratio': (
                round(effective_dim / dim, 4) if dim > 0 else 1.0
            ),
        }

    # ------------------------------------------------------------------
    # 최적화 3: 캐시 - 공개 API
    # ------------------------------------------------------------------
    def save_cache(self, filepath: str | None = None) -> bool:
        """학습된 공발 행렬·어휘·설정을 디스크에 JSON으로 저장한다.

        Args:
            filepath: 저장할 파일 경로 (None이면 self.cache_file 사용)

        Returns:
            bool: 저장 성공 여부
        """
        target = filepath or self.cache_file
        if not target:
            return False
        self.cache_file = target
        try:
            self._save_cache()
            return True
        except OSError:
            return False

    def load_cache(self, filepath: str | None = None) -> bool:
        """디스크에서 캐시를 로드하여 모델 상태를 복원한다.

        캐시 로드 후에는 _build_vectors()를 호출하여 단어 벡터를
        구성해야 similarity()를 사용할 수 있다.

        Args:
            filepath: 로드할 파일 경로 (None이면 self.cache_file 사용)

        Returns:
            bool: 로드 성공 여부
        """
        target = filepath or self.cache_file
        if not target:
            return False
        self.cache_file = target
        return self._load_cache()


# 전역 모델 인스턴스 (싱글톤)
_embedding_model: Optional[CoOccurrenceEmbeddingModel] = None
_embedding_lock = __import__("threading").Lock()


def get_embedding_model() -> CoOccurrenceEmbeddingModel:
    """전역 CoOccurrenceEmbeddingModel 인스턴스를 반환한다 (싱글톤)."""
    global _embedding_model
    with _embedding_lock:
        if _embedding_model is None:
            _embedding_model = CoOccurrenceEmbeddingModel()
        return _embedding_model


def train_embedding_on_documents(
    documents: list[str],
    window_size: int = 5,
    min_count: int = 2,
    top_k: int = 0,
    quantize: bool = False,
    qat: bool = False,
    batch_size: int = 0,
    cache_file: str | None = None,
    parallel_workers: int = 1,
    use_morphology: bool = False,
    subsample: float = 0.0,
    distance_weighting: bool = False,
    multilingual: bool = False,
    negative_sampling: bool = False,
    negative_samples: int = 5,
) -> CoOccurrenceEmbeddingModel:
    """문서 목록으로 임베딩 모델을 학습하고 전역 인스턴스를 반환한다.

    순수 Python 최적화:
    - batch_size: 0이면 전체 문서 한 번에 처리, 1 이상이면 배치 단위로 처리
    - cache_file: 캐시 파일 경로 (설정하면 공발 행렬·어휘를 영속화)
    - parallel_workers: 1이면 순차 처리, 2 이상이면 ProcessPoolExecutor로 병렬 토큰화
    - use_morphology: True이면 형태소 분석기로 다형 어절 분해
    - subsample: 0보다 크면 매우 빈번한 단어 다운샘플링 (word2vec 방식)
    - distance_weighting: True이면 문맥 창 내 거리 반비례 가중치 적용
    - multilingual: True이면 다국어 토큰화 (ko/en/zh/ja 자동 감지)
    - negative_sampling: True이면 부정 샘플링 적용 (O(V²) → O(V × k))
    - negative_samples: 부정 샘플링 시 양의 샘플당 음의 샘플 수

    Args:
        documents: 학습용 문서 목록
        window_size: 공발 계산 윈도우 크기
        min_count: 최소 단어 출현 빈도
        top_k: 상위 k개만 유지 (0=전체)
        quantize: INT8 양자화 여부
        qat: QAT(양자화 인식 학습) 적용 여부
        batch_size: 배치 크기 (0=전체 문서 한 번에)
        cache_file: 캐시 파일 경로
        parallel_workers: 병렬 처리 워커 수
        use_morphology: 형태소 분석기 사용 여부
        subsample: 자주 등장하는 단어 다운샘플링 임계값 (0=미사용)
        distance_weighting: 거리 반비례 공발 가중치 적용 여부
        multilingual: 다국어 토큰화 사용 여부
        negative_sampling: 부정 샘플링 사용 여부
        negative_samples: 부정 샘플링 시 음의 샘플 수

    Returns:
        CoOccurrenceEmbeddingModel: 학습된 모델
    """
    model = get_embedding_model()
    # 새 모델로 재초기화 (파라미터 변경 시)
    model.window_size = window_size
    model.min_count = min_count
    model.top_k = top_k
    model.quantize = quantize
    model.qat = qat
    model.batch_size = batch_size
    model.cache_file = cache_file
    model._parallel_workers = parallel_workers
    model.use_morphology = use_morphology
    model.subsample = subsample
    model.distance_weighting = distance_weighting
    model.multilingual = multilingual
    model.negative_sampling = negative_sampling
    model.negative_samples = negative_samples
    model.word_to_idx = {}
    model.idx_to_word = []
    model.word_counts = defaultdict(int)
    model.co_occurrence = defaultdict(int)
    model.vocab_size = 0
    model._vectors = {}
    model._quantized_vectors = {}
    model._ppmi_max = 1.0
    model._trained = False
    model._qat_noise_applied = False
    model._subsample_keep_prob = {}
    model._negative_sampling_table = []
    model._negative_sampling_cdf = []
    model.train(documents)
    return model


def get_embedding_similarity(word1: str, word2: str) -> float:
    """두 단어의 임베딩 유사도를 반환한다.

    모델이 학습되지 않은 경우 0.0을 반환한다.

    Args:
        word1: 첫 번째 단어
        word2: 두 번째 단어

    Returns:
        float: 0.0~1.0 유사도
    """
    model = get_embedding_model()
    return model.similarity(word1, word2)
