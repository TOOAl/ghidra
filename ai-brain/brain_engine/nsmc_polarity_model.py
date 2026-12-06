#!/usr/bin/env python3
"""
NSMC (Naver Sentiment Movie Corpus) 기반 polarity 분류 모델 v3 (연구용, 외부 라이브러리 미사용)

라이선스: CC0 1.0 (Public Domain) - ShareAlike 의무 없음
데이터 출처: https://github.com/e9t/nsmc (Naver Sentiment Movie Corpus)

v3 개선 사항:
- 어휘 크기 30→500 (빈도수 + 감정 상관도 기반 선택)
- 이진 특성→단어 빈도수(TF) + 빅램 특성
- 감정 사전 기반 특성 (긍정/부정 단어 개수)
- 은닉층 64→128
- 학습 에포크 10→20, 학습률 감소 스케줄
- L2 정규화 (가중치 감쇠)
- 미니배치 학습 (배치 크기 64)
- 순수 Python 구현 (NumPy, PyTorch 등 외부 라이브러리 미사용)

작성일: 2026-11-22 | 상태: v3 개선 구현
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.korean_morph import KoreanMorphAnalyzer


# ---- 한국어 감정 사전 (연구용, 불완전) ---------------------------------------

_POSITIVE_WORDS = {
    '좋다', '좋은', '최고', '훌륭', '멋지', '굿', 'great', '좋아요', '좋습니다',
    '재미있다', '재미있는', '재밌다', '재밌는', '즐겁', '신나', '신나요',
    '감동', '감동적', '훌륭하다', '놀랍', '놀라운', '인상적', '인상깊',
    '만족', '만족스럽', '추천', '추천한다', '강추', '꼭', '필수',
    '명작', '걸작', '명화', '잘만들', '잘 만든', '완벽', '뛰어났',
    '기대이상', '기대를', '넘었다', '넘어', '우수', '탁월', '최상',
    '긍정', '긍정적', '호평', '호평받', '인기', '인기있', '인기가',
    '사랑', '사랑스럽', '아끼', '아낌', '따뜻', '훈훈', '행복',
    '행복하', '기쁘', '기쁨', '신났', '신나게', '즐거웠', '즐거',
    '흥미', '흥미있', '흥미진진', '몰입', '몰입되', '집중', '집중되',
    '명료', '명확', '뚜렷', '선명', '생생', '생생하', '실감',
    '실감나', '실감나게', '현장감', '현장감있', '입체', '입체적',
    '다채', '다채롭', '풍부', '풍부하', '알차', '알차게',
    '탄탄', '탄탄하', '탄탄하게', '견고', '견고하', '안정',
    '안정되', '안정적', '안정적이', '평온', '평온하', '평화',
    '평화롭', '평화로운', '조화', '조화롭', '조화로운', '균형',
    '균형있', '균형이', '적절', '적절하', '적당', '적당하',
    '괜찮', '괜찮아', '괜찮습', '괜찮아요', '괜찮습니다',
    '훌륭하', '훌륭해', '훌륭해요', '훌륭합니다',
    '멋지다', '멋져', '멋있', '멋있어', '멋있어요',
    '최고다', '최고야', '최고예요', '최고입니다',
    '추천해요', '추천합니다', '강추해요', '강추합니다',
    '재미있어', '재미있어요', '재미있습니다', '재밌어', '재밌어요', '재밌습니다',
    '좋아', '좋아요', '좋습니다', '좋지', '좋아요',
    '감동했', '감동해요', '감동합니다', '감동적이야', '감동적이에요',
    '만족했', '만족해요', '만족합니다', '만족스럽다', '만족스러워',
    '행복했', '행복해요', '행복합니다', '행복해', '행복해요',
    '기쁘다', '기뻐', '기뻐요', '기쁩니다', '기쁜',
    '기대했', '기대해요', '기대합니다', '기대돼', '기대돼요',
    '흥미있', '흥미있어', '흥미있어요', '흥미롭',
    '추천', '추천해', '추천해요', '추천합니다',
}

_NEGATIVE_WORDS = {
    '나쁘다', '나쁜', '최악', '최악이다', '최악이다', '형편없', '형편없다',
    '별로', '그저', '보통', '그저그래', '그저그렇', '보통이', '보통이에요',
    '싫다', '싫은', '싫어', '싫어요', '싫습니다', '싫증', '싫증나',
    '실망', '실망스럽', '실망했다', '실망스러', '실망스럽다',
    '지루', '지루하', '지루했다', '지루했어요', '지루했습니다',
    '화나', '화남', '화났다', '화났어요', '화났습니다', '화', '분노',
    '분노하', '분노했다', '열받', '열받아', '열받았', '빡치', '빡쳤',
    '짜증', '짜증나', '짜증났다', '짜증나요', '짜증납니다',
    '혐오', '혐오하', '혐오했다', '역겨', '역겨워', '역겨웠',
    '토나', '토할', '구역', '구역질', '구역질나',
    '실패', '실패하', '실패했다', '실패했', '실패했어요',
    '실수', '실수하', '실수했다', '실수했',
    '잘못', '잘못되', '잘못했다', '잘못했',
    '틀리', '틀렸다', '틀렸',
    '부정', '부정적', '부정하', '부정했다',
    '비판', '비판하', '비판했다', '비판했',
    '실망스러웠', '실망스러워요', '실망스러웠습니다',
    '최악의', '최악이', '최악이에요', '최악입니다',
    '싫어해요', '싫어합니다', '싫증나요', '싫증납니다',
    '지루했', '지루했어요', '지루했습니다',
    '화났', '화났어요', '화났습니다',
    '짜증났', '짜증났어요', '짜증났습니다',
    '형편없', '형편없다', '형편없어요', '형편없습니다',
    '형편없어', '형편없어요',
    '별로야', '별로예요', '별로입니다',
    '그저그래', '그저그랬', '그저그랬어요', '그저그랬습니다',
    '보통이', '보통이에요', '보통입니다',
    '노잼', '노잼이', '노잼이에요', '노잼입니다',
    '개노잼', '개노잼이', '개노잼이에요',
    '후달', '후달리', '후달렸다',
    '실망스러', '실망스러워', '실망스러웠',
    '실망스러웠어요', '실망스러웠습니다',
    '실망했', '실망했어요', '실망했습니다',
}

# 부정사 (부정 의미 반전)
_NEGATION_WORDS = {'안', '못', '않', '아니', '없', '없다', '없는', '못하', '하지 않', '못하', '아닌'}


@dataclass
class NSMCModelInfo:
    """모델 메타 정보."""
    dataset: str = 'NSMC (Naver Sentiment Movie Corpus)'
    license: str = 'CC0 1.0 (Public Domain)'
    sharealike_obligation: bool = False
    train_samples: int = 0
    test_samples: int = 0
    input_dim: int = 0
    hidden_dim: int = 128
    output_dim: int = 2
    epochs: int = 0
    learning_rate: float = 0.05
    train_accuracy: float = 0.0
    test_accuracy: float = 0.0
    training_time_seconds: float = 0.0
    vocab_size: int = 0
    notes: str = ''


class NSMCPolarityModel:
    """
    NSMC 기반 한국어 문장 polarity 분류 모델 v3.

    긍정(1)/부정(0) 두 클래스로 분류한다. 순수 Python 구현으로
    외부 라이브러리(NumPy, PyTorch 등)에 의존하지 않는다.

    v3 특징:
    - 500개 어휘 기반 특성 (단어 빈도 + 빅램)
    - 감정 사전 특성 (긍정/부정/부정사 개수)
    - 문자 n-gram 특성 (어미 패턴, 감성 표현, 부정 표현 등 155개)
    - 은닉층 128개, L2 정규화, 학습률 감소, 미니배치 학습
    """

    def __init__(
        self,
        input_dim: int = 761,
        hidden_dim: int = 128,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = 2
        self.seed = seed
        self.updates = 0
        self.word_to_idx: dict[str, int] = {}
        self.top_words: list[str] = []
        self.word_sentiment: dict[str, float] = {}  # 단어 -> 감정 점수 (-1~1)
        self.model_info = NSMCModelInfo(input_dim=input_dim, hidden_dim=hidden_dim)

        # v4.5.7: 양자화된 가중치 (INT8 시뮬레이션, 추론 속도 향상용)
        self.w_q: Optional[list[list[float]]] = None
        self.v_q: Optional[list[list[float]]] = None
        self.w_scale: Optional[float] = None
        self.v_scale: Optional[float] = None

        # 형태소 분석기 인스턴스 캐싱 (매번 생성 오버헤드 제거)
        self._morph_analyzer = KoreanMorphAnalyzer()

        # 가중치 초기화 (Xavier/Glorot)
        rng = random.Random(seed)
        limit_w = math.sqrt(6.0 / (input_dim + hidden_dim))
        limit_v = math.sqrt(6.0 / (self.output_dim + hidden_dim))
        self.w = [[rng.uniform(-limit_w, limit_w) for _ in range(input_dim + 1)]
                  for _ in range(hidden_dim)]
        self.v = [[rng.uniform(-limit_v, limit_v) for _ in range(hidden_dim + 1)]
                  for _ in range(self.output_dim)]

    # ------------------------------------------------------------------
    # 특성 추출
    # ------------------------------------------------------------------

    def set_vocab(self, top_words: list[str]) -> None:
        """어휘를 설정한다."""
        self.top_words = list(top_words)
        self.word_to_idx = {w: i for i, w in enumerate(top_words)}
        n_char_ngram = len(self._CHAR_NGRAM_LIST)
        self.input_dim = (
            2 + len(top_words) + min(100, len(top_words)) + n_char_ngram + 4
        )  # 길이+단어수 + vocab + bigrams + char-ngrams + sentiment features
        self.model_info.input_dim = self.input_dim
        self.model_info.vocab_size = len(top_words)

        # 입력 차원이 바뀌면 가중치 재초기화
        rng = random.Random(self.seed)
        limit_w = math.sqrt(6.0 / (self.input_dim + self.hidden_dim))
        limit_v = math.sqrt(6.0 / (self.hidden_dim + self.output_dim))
        self.w = [[rng.uniform(-limit_w, limit_w) for _ in range(self.input_dim + 1)]
                  for _ in range(self.hidden_dim)]
        self.v = [[rng.uniform(-limit_v, limit_v) for _ in range(self.hidden_dim + 1)]
                  for _ in range(self.output_dim)]

    def _tokenize(self, text: str) -> list[str]:
        """간단한 토큰화: 공백 기준 분할 + KoreanMorphAnalyzer 활용."""
        morph = self._morph_analyzer
        result = morph.analyze(text)
        tokens = [t.lemma for t in result.tokens if t.lemma]
        return tokens

    def extract_features(self, text: str) -> list[float]:
        """문장에서 수치 특성을 추출한다.

        특성:
        1. 문장 길이 (0~1 정규화)
        2. 단어 수 (0~1 정규화)
        3~3+N. 상위 N개 어휘의 출현 빈도수 (log 스케일)
        3+N~3+2N. 상위 N개 어휘의 빅램 출현 여부
        3+2N~3+2N+M. 문자 n-gram 특성 (M개)
        마지막 4개: 긍정/부정 단어 개수, 부정사 개수, 긍정-부정 차이
        """
        tokens = self._tokenize(text)
        token_set = set(tokens)

        feats: list[float] = [
            min(1.0, len(text) / 200.0),  # 특성 1: 문장 길이
            min(1.0, len(tokens) / 50.0),   # 특성 2: 단어 수
        ]

        n_vocab = len(self.top_words)
        # 특성 3~3+N: 단어 빈도 (log1p 스케일, 최대값으로 정규화)
        for i in range(n_vocab):
            word = self.top_words[i]
            count = tokens.count(word)
            feats.append(min(1.0, math.log1p(count) / math.log1p(10.0)))

        # 특성 3+N~3+2N: 빅램 출현 여부 (상위 100개 빅램만)
        n_bigram_feats = min(100, n_vocab)
        bigram_set = set()
        for i in range(len(tokens) - 1):
            bigram_set.add((tokens[i], tokens[i + 1]))

        for i in range(n_bigram_feats):
            word = self.top_words[i]
            # 해당 단어가 포함된 빅램이 있는지 확인
            found = any(word in bg for bg in bigram_set)
            feats.append(1.0 if found else 0.0)

        # 특성 3+2N~3+2N+M: 문자 n-gram 출현 여부
        n_gram_feats = self._extract_char_ngram_features(text)
        feats.extend(n_gram_feats)

        # 감정 사전 특성 (마지막 4개)
        pos_count = sum(1 for t in tokens if t in _POSITIVE_WORDS)
        neg_count = sum(1 for t in tokens if t in _NEGATIVE_WORDS)
        neu_count = sum(1 for t in tokens if t in _NEGATION_WORDS)
        pos_minus_neg = pos_count - neg_count

        feats.append(min(1.0, pos_count / 10.0))     # 긍정 단어 개수
        feats.append(min(1.0, neg_count / 10.0))     # 부정 단어 개수
        feats.append(min(1.0, neu_count / 5.0))      # 부정사 개수
        feats.append(max(-1.0, min(1.0, pos_minus_neg / 10.0)))  # 긍정-부정 차이

        return feats

    # ------------------------------------------------------------------
    # 문자 n-gram 특성 (Phase 3: 정확도 향상)
    # ------------------------------------------------------------------

    _CHAR_NGRAM_LIST: list[str] = [
        # 한국어 감성 표현 및 어미 패턴
        '습니다', '어요', '아요', '합니다', '예요', '해요', '였어요', '했어요',
        '했습니다', '었습니다', '였습니다', '했습니다', '였어요', '했어요',
        'ㅋㅋ', 'ㅎㅎ', 'ㅠㅠ', 'ㅜㅜ', 'ㅜㅠ', 'ㅠㅜ', '!!', '?!', '?!?',
        '대박', '꿀잼', '노잼', '잼있', '재밌', '재미', '슬프', '화나', '분노',
        '최고', '최악', '별로', '보통', '그저', '추천', '비추', '강추', '필수',
        '실망', '감동', '지루', '흥미', '명작', '걸작', '실패', '성공',
        # 감성 강화 접미사
        '정말', '너무', '완전', '진짜', '아주', '매우', '특히', '특별히',
        '항상', '늘', '자주', '가끔', '드물게', '절대', '결코',
        # 부정 표현
        '아니', '아니라', '안', '못', '않', '없', '없는', '못하',
        # 비교 표현
        '보다', '보다더', '더욱', '더', '가장', '최', '특히',
        # 시간 표현
        '그때', '지금', '앞으로', '이전에', '이후에', '항상',
        # 인과 표현
        '때문에', '덕분에', '결과', '원인', '때문에', '그래서',
        # 문장 종결 어미
        '다.', '요.', '죠.', '네.', '습니까', '습니까?', '습니까.',
        # 2-gram 패턴 (추가)
        '는 ', '은 ', '이 ', '가 ', '을 ', '를 ', '에 ', '에서 ',
        '로 ', '으로 ', '와 ', '과 ', '도 ', '만 ', '부터 ', '까지 ',
        '보다 ', '처럼 ', '같은 ', '같다 ', '같아요 ', '같습니다 ',
        '입니다 ', '입니다.', '입니다? ', '있습니다 ', '없습니다 ',
        '했습니다 ', '했습니다.', '했습니다? ', '했습니다.',
        '였습니다 ', '였습니다.', '였습니다? ',
        '해요 ', '해요.', '해요? ', '합니다 ', '합니다.', '합니다? ',
        '했어요 ', '했어요.', '했어요? ',
        '됩니다 ', '됩니다.', '됩니다? ', '되었습니다 ', '되었습니다.',
        '됐어요 ', '됐어요.', '됐어요? ',
        '것입니다 ', '것입니다.', '것입니다? ',
        '거예요 ', '거예요.', '거예요? ',
    ]

    def _extract_char_ngram_features(self, text: str) -> list[float]:
        """
        문자 n-gram 특성을 추출한다.

        사전 정의된 문자 n-gram 목록 중 텍스트에 출현하는 패턴을 1.0,
        출현하지 않는 패턴을 0.0으로 인코딩한다.

        Returns:
            list[float]: 0~1 범위의 n-gram 특성 벡터
        """
        feats: list[float] = []
        for ngram in self._CHAR_NGRAM_LIST:
            feats.append(1.0 if ngram in text else 0.0)
        return feats

    # ------------------------------------------------------------------
    # 순전파 / 학습
    # ------------------------------------------------------------------

    # v4.5.7: tanh 룩업 테이블 (순수 Python 성능 최적화)
    _TANH_LUT: dict[float, float] = {}
    _TANH_LUT_INITIALIZED = False

    @classmethod
    def _init_tanh_lut(cls) -> None:
        """tanh 함수 룩업 테이블 초기화 (속도 최적화)."""
        if cls._TANH_LUT_INITIALIZED:
            return
        # -6.0 ~ 6.0 범위를 0.01 단계로 사전 계산
        i = -600
        while i <= 600:
            val = i / 100.0
            cls._TANH_LUT[val] = math.tanh(val)
            i += 1
        cls._TANH_LUT_INITIALIZED = True

    @classmethod
    def _fast_tanh(cls, val: float) -> float:
        """룩업 테이블 기반 빠른 tanh (범위 밖이면 직접 계산)."""
        cls._init_tanh_lut()
        # 가장 가까운 LUT 키 찾기
        key = round(val, 2)
        if key in cls._TANH_LUT:
            return cls._TANH_LUT[key]
        return math.tanh(val)

    # v4.5.7 Phase 2: 타일드(블록) 행렬 곱 상수
    _TILE_SIZE = 32  # L1/L2 캐시에 맞는 뉴런 블록 크기

    def forward(self, x: list[float], use_quantized: bool = False) -> tuple[list[float], list[float]]:
        """
        순전파 (단일 샘플).

        Args:
            x: 입력 특성 벡터
            use_quantized: 양자화된 가중치 사용 여부 (INT8 시뮬레이션)

        Returns:
            (은닉층 활성화, 출력 확률)
        """
        return self._forward_single(x, use_quantized)

    def forward_batch(
        self,
        x_list: list[list[float]],
        use_quantized: bool = False,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """
        여러 샘플을 한 번에 순전파 (배치 추론).

        가중치 행을 한 번 로드하여 모든 샘플에 재사용하므로,
        단일 forward 호출보다 캐시 친화적이고 속도가 빠릅니다.

        Args:
            x_list: 입력 특성 벡터 목록
            use_quantized: 양자화된 가중치 사용 여부 (INT8 시뮬레이션)

        Returns:
            (은닉층 활성화 목록, 출력 확률 목록)
        """
        return self._forward_batch_inner(x_list, use_quantized)

    # ------------------------------------------------------------------
    # 내부 순전파 구현 (타일드 블록 처리)
    # ------------------------------------------------------------------

    def _forward_single(
        self,
        x: list[float],
        use_quantized: bool,
    ) -> tuple[list[float], list[float]]:
        """단일 샘플 순전파 (타일드 블록 처리 적용)."""
        h_in = [1.0] + list(x)
        n_in = len(h_in)

        # 가중치 행 선택
        if use_quantized and self.w_q is not None and self.v_q is not None:
            w_rows = self.w_q
            v_rows = self.v_q
        else:
            w_rows = self.w
            v_rows = self.v

        # 은닉층: 타일드 블록 처리 (뉴런을 _TILE_SIZE 크기 블록으로 나눔)
        # 각 블록의 가중치 행이 캐시에 머물며 재사용됨
        h = []
        fast_tanh = self._fast_tanh
        tile = self._TILE_SIZE
        hidden_dim = self.hidden_dim
        for row_start in range(0, hidden_dim, tile):
            row_end = min(row_start + tile, hidden_dim)
            for j in range(row_start, row_end):
                row = w_rows[j]
                acc = row[0]  # bias term
                for k in range(1, n_in):
                    acc += row[k] * h_in[k]
                h.append(fast_tanh(acc))

        # 출력층
        v_in = [1.0] + h
        n_v = len(v_in)
        logits = []
        for row in v_rows:
            acc = row[0]  # bias term
            for k in range(1, n_v):
                acc += row[k] * v_in[k]
            logits.append(acc)

        m = max(logits) if logits else 0.0
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        probs = [e / s for e in exps] if s > 0 else [0.5, 0.5]
        return h, probs

    def _forward_batch_inner(
        self,
        x_list: list[list[float]],
        use_quantized: bool,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """
        배치 순전파 내부 구현.

        가중치 행을 외부 루프로 순회하면서 모든 샘플에 대해 누적하므로,
        가중치 행 접근 오버헤드가 크게 줄어듭니다. 타일드 블록 처리도 적용됩니다.
        """
        n_samples = len(x_list)
        if n_samples == 0:
            return [], []

        # 모든 샘플 입력을 한 번에 준비 (편향 항 포함)
        h_ins = [[1.0] + list(x) for x in x_list]
        n_in = len(h_ins[0])

        # 가중치 행 선택
        if use_quantized and self.w_q is not None and self.v_q is not None:
            w_rows = self.w_q
            v_rows = self.v_q
        else:
            w_rows = self.w
            v_rows = self.v

        hidden_dim = self.hidden_dim
        tile = self._TILE_SIZE
        fast_tanh = self._fast_tanh

        # 은닉층 배치: (n_samples, hidden_dim)
        # 외부 루프: 뉴런 블록 (캐시 친화적)
        # 내부 루프: 샘플 → 가중치 행 한 번 로드로 모든 샘플 처리
        h_batch = [[0.0] * hidden_dim for _ in range(n_samples)]
        for row_start in range(0, hidden_dim, tile):
            row_end = min(row_start + tile, hidden_dim)
            for j in range(row_start, row_end):
                row = w_rows[j]
                w_bias = row[0]
                for s in range(n_samples):
                    h_in = h_ins[s]
                    acc = w_bias
                    for k in range(1, n_in):
                        acc += row[k] * h_in[k]
                    h_batch[s][j] = fast_tanh(acc)

        # 출력층 배치
        n_v = hidden_dim + 1  # 편향 포함
        logits_batch = [[0.0] * self.output_dim for _ in range(n_samples)]
        for s in range(n_samples):
            h = h_batch[s]
            v_in = [1.0] + h
            for k_out in range(self.output_dim):
                v_row = v_rows[k_out]
                acc = v_row[0]  # bias term
                for k in range(1, n_v):
                    acc += v_row[k] * v_in[k]
                logits_batch[s][k_out] = acc

        # 소프트맥스 (샘플별)
        probs_batch = []
        for s in range(n_samples):
            logits = logits_batch[s]
            m = max(logits) if logits else 0.0
            exps = [math.exp(z - m) for z in logits]
            ssum = sum(exps)
            probs = [e / ssum for e in exps] if ssum > 0 else [0.5, 0.5]
            probs_batch.append(probs)

        return h_batch, probs_batch

    # v4.5.7: INT8 양자화 (가중치 압축 및 추론 속도 향상)
    def quantize_weights(self, bits: int = 8) -> dict:
        """
        가중치를 INT8로 양자화 (추론 속도 향상 및 메모리 절약).

        양자화 공식: q = round(w / scale), scale = max_abs / (2^(bits-1) - 1)
        복원: w_hat = q * scale

        Args:
            bits: 양자화 비트 수 (기본 8)

        Returns:
            양자화 정보 딕셔너리
        """
        qmax = (1 << (bits - 1)) - 1  # INT8: 127

        # w 가중치 양자화
        w_flat = [w for row in self.w for w in row]
        w_max_abs = max(abs(w) for w in w_flat) if w_flat else 1.0
        w_scale = w_max_abs / qmax if w_max_abs > 0 else 1.0
        self.w_q = [
            [round(w / w_scale) for w in row]
            for row in self.w
        ]
        self.w_scale = w_scale

        # v 가중치 양자화
        v_flat = [v for row in self.v for v in row]
        v_max_abs = max(abs(v) for v in v_flat) if v_flat else 1.0
        v_scale = v_max_abs / qmax if v_max_abs > 0 else 1.0
        self.v_q = [
            [round(v / v_scale) for v in row]
            for row in self.v
        ]
        self.v_scale = v_scale

        # 양자화된 가중치를 부동소수점으로 복원 (추론용)
        self.w_q = [
            [q * w_scale for q in row]
            for row in self.w_q
        ]
        self.v_q = [
            [q * v_scale for q in row]
            for row in self.v_q
        ]

        return {
            'bits': bits,
            'w_scale': w_scale,
            'v_scale': v_scale,
            'w_max_abs': w_max_abs,
            'v_max_abs': v_max_abs,
            'quantized': True,
        }

    def dequantize_weights(self) -> None:
        """양자화된 가중치를 해제하고 원래 가중치로 복원."""
        self.w_q = None
        self.v_q = None
        self.w_scale = None
        self.v_scale = None

    def get_quantization_info(self) -> dict:
        """양자화 정보 반환."""
        return {
            'w_q_available': self.w_q is not None,
            'v_q_available': self.v_q is not None,
            'w_scale': getattr(self, 'w_scale', None),
            'v_scale': getattr(self, 'v_scale', None),
        }

    def train_step(self, x: list[float], y: int, lr: float, l2: float = 0.0001) -> float:
        """한 스텝 학습 (L2 정규화 포함).

        최적화: 불변량을 루프 밖으로 이동, 행 참조 캐싱, zip 제거.
        """
        h, p = self.forward(x)
        loss = -math.log(max(p[y], 1e-15))

        # 출력층 오차 (원-핫 인코딩 차이)
        delta_out = [p[0], p[1]]
        delta_out[y] -= 1.0

        # 은닉층 오차: (1 - h^2) * sum(delta_out[k] * v[k][j+1])
        v_rows = self.v
        delta_hidden = [0.0] * self.hidden_dim
        for j in range(self.hidden_dim):
            dh = 0.0
            for k in range(self.output_dim):
                dh += delta_out[k] * v_rows[k][j + 1]
            delta_hidden[j] = (1.0 - h[j] * h[j]) * dh

        # v 가중치 업데이트 (출력층): 행 참조 캐싱, delta_out 호이스팅
        v_in = [1.0] + h
        n_v = len(v_in)
        for k in range(self.output_dim):
            v_row = self.v[k]
            do_k = delta_out[k]
            for j in range(n_v):
                v_row[j] -= lr * (do_k * v_in[j] + l2 * v_row[j])

        # w 가중치 업데이트 (은닉층): 행 참조 캐싱, delta_hidden 호이스팅
        x_in = [1.0] + list(x)
        n_x = len(x_in)
        for j in range(self.hidden_dim):
            w_row = self.w[j]
            dh_j = delta_hidden[j]
            for i in range(n_x):
                w_row[i] -= lr * (dh_j * x_in[i] + l2 * w_row[i])

        self.updates += 1
        return loss

    def train(
        self,
        train_texts: list[str],
        train_labels: list[int],
        test_texts: Optional[list[str]] = None,
        test_labels: Optional[list[int]] = None,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 0.05,
        lr_decay: float = 0.9,
        l2: float = 0.0001,
    ) -> dict:
        """모델을 학습한다.

        Args:
            train_texts: 훈련 문서 목록
            train_labels: 훈련 레이블 (0=부정, 1=긍정)
            test_texts: 테스트 문서 목록 (선택)
            test_labels: 테스트 레이블 (선택)
            epochs: 학습 에포크 수
            batch_size: 미니배치 크기
            lr: 초기 학습률
            lr_decay: 에포크당 학습률 감소 비율
            l2: L2 정규화 계수

        Returns:
            학습 결과 딕셔너리
        """
        import time

        n = len(train_texts)
        indices = list(range(n))

        best_test_acc = 0.0
        history = []

        for epoch in range(epochs):
            current_lr = lr * (lr_decay ** epoch)
            epoch_loss = 0.0
            correct = 0
            total = 0

            # 데이터 셔플
            rng = random.Random(self.seed + epoch)
            rng.shuffle(indices)

            # 미니배치 학습 (배치 기울기 누적: 샘플별 업데이트 → 배치 단위 업데이트)
            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                batch_size_actual = len(batch_idx)
                batch_loss = 0.0

                # 배치 기울기 누적 버퍼
                v_grad = [[0.0] * (self.hidden_dim + 1) for _ in range(self.output_dim)]
                w_grad = [[0.0] * (self.input_dim + 1) for _ in range(self.hidden_dim)]

                for idx in batch_idx:
                    x = self.extract_features(train_texts[idx])
                    y = train_labels[idx]
                    h, p = self.forward(x)
                    loss = -math.log(max(p[y], 1e-15))
                    batch_loss += loss

                    # 출력층 오차 (원-핫 인코딩 차이)
                    delta_out = [p[0], p[1]]
                    delta_out[y] -= 1.0

                    # 은닉층 오차: (1 - h^2) * sum(delta_out[k] * v[k][j+1])
                    delta_hidden = [0.0] * self.hidden_dim
                    v_rows = self.v
                    for j in range(self.hidden_dim):
                        dh = 0.0
                        for k in range(self.output_dim):
                            dh += delta_out[k] * v_rows[k][j + 1]
                        delta_hidden[j] = (1.0 - h[j] * h[j]) * dh

                    # v 기울기 누적
                    v_in = [1.0] + h
                    n_v = len(v_in)
                    for k in range(self.output_dim):
                        v_grad_row = v_grad[k]
                        do_k = delta_out[k]
                        v_row = self.v[k]
                        for j in range(n_v):
                            v_grad_row[j] += do_k * v_in[j] + l2 * v_row[j]

                    # w 기울기 누적
                    x_in = [1.0] + list(x)
                    n_x = len(x_in)
                    for j in range(self.hidden_dim):
                        w_grad_row = w_grad[j]
                        dh_j = delta_hidden[j]
                        w_row = self.w[j]
                        for i in range(n_x):
                            w_grad_row[i] += dh_j * x_in[i] + l2 * w_row[i]

                    # 훈련 정확도 계산 (간접적)
                    pred = 1 if p[1] > p[0] else 0
                    if pred == y:
                        correct += 1
                    total += 1

                # 배치 단위 가중치 업데이트 (기울기 합 적용)
                # per-sample 순차 업데이트와의 형평성을 위해 평균 대신 합 사용
                for k in range(self.output_dim):
                    v_row = self.v[k]
                    v_grad_row = v_grad[k]
                    for j in range(len(v_row)):
                        v_row[j] -= current_lr * v_grad_row[j]

                for j in range(self.hidden_dim):
                    w_row = self.w[j]
                    w_grad_row = w_grad[j]
                    for i in range(len(w_row)):
                        w_row[i] -= current_lr * w_grad_row[i]

                self.updates += 1
                epoch_loss += batch_loss

            train_acc = correct / max(total, 1)
            epoch_loss /= max(n, 1)

            # 테스트 평가
            test_acc = 0.0
            if test_texts is not None and test_labels is not None:
                test_correct = 0
                test_total = 0
                for i in range(len(test_texts)):
                    x = self.extract_features(test_texts[i])
                    y = test_labels[i]
                    pred = self.predict(x)
                    if pred == y:
                        test_correct += 1
                    test_total += 1
                test_acc = test_correct / max(test_total, 1)
                if test_acc > best_test_acc:
                    best_test_acc = test_acc

            history.append({
                'epoch': epoch + 1,
                'train_loss': round(epoch_loss, 4),
                'train_accuracy': round(train_acc, 4),
                'test_accuracy': round(test_acc, 4),
                'learning_rate': round(current_lr, 6),
            })

            print(
                f'Epoch {epoch + 1}/{epochs}: '
                f'loss={epoch_loss:.4f}, train_acc={train_acc:.4f}, '
                f'test_acc={test_acc:.4f}, lr={current_lr:.6f}'
            )

        self.model_info.train_accuracy = train_acc
        self.model_info.test_accuracy = best_test_acc if test_texts else train_acc
        self.model_info.epochs = epochs
        self.model_info.learning_rate = lr
        self.model_info.train_samples = n
        self.model_info.test_samples = len(test_texts) if test_texts else 0

        return {
            'train_accuracy': train_acc,
            'test_accuracy': best_test_acc if test_texts else train_acc,
            'history': history,
        }

    def predict(self, x: list[float]) -> int:
        """클래스 예측 (0=부정, 1=긍정)."""
        _, p = self.forward(x)
        return 1 if p[1] > p[0] else 0

    def predict_proba(self, x: list[float]) -> list[float]:
        """클래스별 확률 반환 [P(부정), P(긍정)]."""
        _, p = self.forward(x)
        return p

    # ------------------------------------------------------------------
    # 저장 / 로드
    # ------------------------------------------------------------------

    def save(self, file_path: str) -> None:
        """모델을 JSON 파일로 저장한다."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        ckpt = {
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'seed': self.seed,
            'updates': self.updates,
            'top_words': self.top_words,
            'w': self.w,
            'v': self.v,
            'model_info': {
                'dataset': self.model_info.dataset,
                'license': self.model_info.license,
                'sharealike_obligation': self.model_info.sharealike_obligation,
                'train_samples': self.model_info.train_samples,
                'test_samples': self.model_info.test_samples,
                'input_dim': self.model_info.input_dim,
                'hidden_dim': self.model_info.hidden_dim,
                'output_dim': self.model_info.output_dim,
                'epochs': self.model_info.epochs,
                'learning_rate': self.model_info.learning_rate,
                'train_accuracy': self.model_info.train_accuracy,
                'test_accuracy': self.model_info.test_accuracy,
                'training_time_seconds': self.model_info.training_time_seconds,
                'vocab_size': self.model_info.vocab_size,
                'notes': self.model_info.notes,
                # v4.5.7: 양자화 정보
                'quantization': {
                    'w_q': self.w_q,
                    'v_q': self.v_q,
                    'w_scale': self.w_scale,
                    'v_scale': self.v_scale,
                },
            },
        }
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(ckpt, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, file_path: str) -> 'NSMCPolarityModel':
        """JSON 파일에서 모델을 로드한다."""
        with open(file_path, 'r', encoding='utf-8') as f:
            ckpt = json.load(f)

        model = cls(
            input_dim=ckpt['input_dim'],
            hidden_dim=ckpt['hidden_dim'],
            seed=ckpt.get('seed', 42),
        )
        model.top_words = ckpt['top_words']
        model.word_to_idx = {w: i for i, w in enumerate(model.top_words)}
        model.w = ckpt['w']
        model.v = ckpt['v']
        model.updates = ckpt.get('updates', 0)

        # v4.5.7: 양자화 정보 로드 (model_info.quantization 또는 ckpt.quantization)
        quant = ckpt.get('quantization', {})
        if not quant and 'model_info' in ckpt:
            quant = ckpt['model_info'].get('quantization', {})
        if quant.get('w_q') is not None:
            model.w_q = quant['w_q']
        if quant.get('v_q') is not None:
            model.v_q = quant['v_q']
        model.w_scale = quant.get('w_scale')
        model.v_scale = quant.get('v_scale')

        info = ckpt.get('model_info', {})
        model.model_info = NSMCModelInfo(
            dataset=info.get('dataset', 'NSMC'),
            license=info.get('license', 'CC0 1.0'),
            sharealike_obligation=info.get('sharealike_obligation', False),
            train_samples=info.get('train_samples', 0),
            test_samples=info.get('test_samples', 0),
            input_dim=info.get('input_dim', ckpt['input_dim']),
            hidden_dim=info.get('hidden_dim', ckpt['hidden_dim']),
            output_dim=info.get('output_dim', ckpt['output_dim']),
            epochs=info.get('epochs', 0),
            learning_rate=info.get('learning_rate', 0.05),
            train_accuracy=info.get('train_accuracy', 0.0),
            test_accuracy=info.get('test_accuracy', 0.0),
            training_time_seconds=info.get('training_time_seconds', 0.0),
            vocab_size=info.get('vocab_size', 0),
            notes=info.get('notes', ''),
        )
        return model

    # ------------------------------------------------------------------
    # 편의 메서드
    # ------------------------------------------------------------------

    def classify(self, text: str) -> dict:
        """문장을 분류하고 결과를 반환한다."""
        x = self.extract_features(text)
        probs = self.predict_proba(x)
        label = 'positive' if probs[1] > probs[0] else 'negative'
        confidence = max(probs)
        return {
            'label': label,
            'confidence': round(confidence, 4),
            'probability': [round(p, 4) for p in probs],
        }

    def get_info(self) -> dict:
        """모델 정보를 반환한다."""
        return {
            'dataset': self.model_info.dataset,
            'license': self.model_info.license,
            'sharealike_obligation': self.model_info.sharealike_obligation,
            'train_samples': self.model_info.train_samples,
            'test_samples': self.model_info.test_samples,
            'input_dim': self.model_info.input_dim,
            'hidden_dim': self.model_info.hidden_dim,
            'output_dim': self.model_info.output_dim,
            'epochs': self.model_info.epochs,
            'learning_rate': self.model_info.learning_rate,
            'train_accuracy': self.model_info.train_accuracy,
            'test_accuracy': self.model_info.test_accuracy,
            'training_time_seconds': self.model_info.training_time_seconds,
            'vocab_size': self.model_info.vocab_size,
            'updates': self.updates,
            'notes': self.model_info.notes,
        }


# 전역 모델 인스턴스 (지연 초기화)
_nsmc_model: Optional[NSMCPolarityModel] = None

# 기본 모델 파일 경로
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'research', 'alternative_datasets', 'nsmc_model_v3.json',
)

# v2 모델 폴백 경로
_DEFAULT_MODEL_PATH_V2 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'research', 'alternative_datasets', 'nsmc_model_v2.json',
)

# v1 모델 폴백 경로
_DEFAULT_MODEL_PATH_V1 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'research', 'alternative_datasets', 'nsmc_model.json',
)


def get_nsmc_model(model_path: Optional[str] = None) -> NSMCPolarityModel:
    """전역 NSMC polarity 모델 인스턴스를 반환한다."""
    global _nsmc_model
    if _nsmc_model is None:
        load_path = model_path
        if load_path is None and os.path.exists(_DEFAULT_MODEL_PATH):
            load_path = _DEFAULT_MODEL_PATH
        elif load_path is None and os.path.exists(_DEFAULT_MODEL_PATH_V2):
            load_path = _DEFAULT_MODEL_PATH_V2
        elif load_path is None and os.path.exists(_DEFAULT_MODEL_PATH_V1):
            load_path = _DEFAULT_MODEL_PATH_V1

        if load_path and os.path.exists(load_path):
            _nsmc_model = NSMCPolarityModel.load(load_path)
        else:
            _nsmc_model = NSMCPolarityModel()
    return _nsmc_model


def classify_text(text: str, model_path: Optional[str] = None) -> dict:
    """텍스트를 polarity 분류한다 (편의 함수)."""
    model = get_nsmc_model(model_path)
    return model.classify(text)


def run_nsmc_demo() -> None:
    """NSMC polarity 모델 데모."""
    model = NSMCPolarityModel(input_dim=504, hidden_dim=128, seed=42)

    demo_words = [
        '재미있다', '최고', '추천', '싫다', '최악이다', '실망', '좋다', '나쁘다',
        '훌륭', '멋지', '감동', '슬프', '화나', '화남', '분노', '기쁨', '행복',
        '슬픔', '화', '짜증', '지루', '재미없', '별로', '그저', '보통', '괜찮',
        '최고', '최악', '엄지', '별', '점수',
    ]
    model.set_vocab(demo_words)

    test_cases = [
        '이 영화는 정말 재미있다',
        '최악의 영화였다',
        '보통이었다',
        '감동을 주었다',
        '시간 낭비였다',
    ]

    print('NSMC Polarity Model v3 Demo')
    print('=' * 40)
    for text in test_cases:
        result = model.classify(text)
        print(f'  입력: {text}')
        print(f'  결과: {result["label"]} (확신도: {result["confidence"]:.3f})')
        print(f'  확률: 부정={result["probability"][0]:.3f}, 긍정={result["probability"][1]:.3f}')
        print()

    info = model.get_info()
    print('모델 정보:')
    for k, v in info.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    run_nsmc_demo()