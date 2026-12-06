"""
텍스트 분석 모듈 (Text Analyzer)

텍스트에서 핵심 문장, 키워드, 감정, 주제를 추출한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 핵심 문장 추출 (TF-IDF 유사도 기반)
  - 키워드 추출 (단어 빈도 + 위치 가중치)
  - 문서 요약 (추출적 요약)
  - 감정 분석 (긍정/부정/중립, 사전 기반)
  - 주제 분류 (키워드 기반 카테고리 매핑)
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class KeywordScore:
    """키워드와 점수."""

    keyword: str
    score: float


@dataclass
class SentenceScore:
    """문장과 점수."""

    sentence: str
    score: float
    position: int


@dataclass
class SentimentResult:
    """감정 분석 결과."""

    sentiment: str  # "positive", "negative", "neutral"
    score: float  # -1.0 ~ 1.0
    positive_words: list[str] = field(default_factory=list)
    negative_words: list[str] = field(default_factory=list)


@dataclass
class TopicResult:
    """주제 분류 결과."""

    topic: str
    confidence: float
    matched_keywords: list[str] = field(default_factory=list)


@dataclass
class TextAnalysisResult:
    """텍스트 분석 결과."""

    text: str
    keywords: list[KeywordScore] = field(default_factory=list)
    key_sentences: list[SentenceScore] = field(default_factory=list)
    summary: str = ""
    sentiment: SentimentResult = field(default_factory=lambda: SentimentResult(sentiment="neutral", score=0.0))
    topics: list[TopicResult] = field(default_factory=list)


class TextAnalyzer:
    """
    텍스트 분석기.

    TF-IDF, 단어 빈도, 감정 사전, 주제 키워드 규칙을 사용하여
    텍스트에서 핵심 정보를 추출한다.

    모든 분석 규칙은 확정적이며 확률 기반이 아니다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    # 기본 감정 사전 (한국어/영어)
    _POSITIVE_WORDS_KO = {
        "좋다", "좋은", "최고", "훌륭", "멋지", "완벽", "성공", "기쁨",
        "행복", "만족", "추천", "긍정", "뛰어난", "우수", "탁월",
        "amazing", "great", "good", "excellent", "wonderful", "fantastic",
        "outstanding", "perfect", "success", "happy", "satisfied",
    }
    _NEGATIVE_WORDS_KO = {
        "나쁘다", "나쁜", "최악", "형편없", "실패", "슬픔", "불행",
        "불만", "부정", "끔찍", " horrible", "terrible", "awful",
        "bad", "worst", "fail", "failure", "sad", "unhappy",
        "disappointed", "poor", "horrible", "awful",
    }

    # 기본 주제 키워드 (한국어/영어)
    _TOPIC_KEYWORDS = {
        "기술": {
            "ko": ["프로그래밍", "코드", "소프트웨어", "하드웨어", "알고리즘",
                   "데이터", "인공지능", "머신러닝", "딥러닝", "클라우드",
                   "서버", "데이터베이스", "네트워크", "보안", "개발"],
            "en": ["programming", "code", "software", "hardware", "algorithm",
                   "data", "ai", "artificial intelligence", "machine learning",
                   "deep learning", "cloud", "server", "database", "network",
                   "security", "development", "python", "javascript"],
        },
        "경제": {
            "ko": ["경제", "주식", "투자", "금융", "은행", "통화", "인플레이션",
                   "디플레이션", "금리", "환율", "무역", "수출", "수입",
                   "기업", "매출", "이익", "손실"],
            "en": ["economy", "stock", "investment", "finance", "bank",
                   "currency", "inflation", "deflation", "interest rate",
                   "exchange rate", "trade", "export", "import", "company",
                   "revenue", "profit", "loss"],
        },
        "과학": {
            "ko": ["과학", "실험", "연구", "물리", "화학", "생물", "천문",
                   "지구과학", "수학", "통계", "가설", "검증", "논문",
                   "논리", "이론", "관찰"],
            "en": ["science", "experiment", "research", "physics", "chemistry",
                   "biology", "astronomy", "earth science", "mathematics",
                   "statistics", "hypothesis", "verification", "paper",
                   "logic", "theory", "observation"],
        },
        "건강": {
            "ko": ["건강", "의학", "의사", "병원", "치료", "운동", "영양",
                   "다이어트", "수면", "정신건강", "스트레스", "예방",
                   "진단", "처방", "약물"],
            "en": ["health", "medical", "doctor", "hospital", "treatment",
                   "exercise", "nutrition", "diet", "sleep", "mental health",
                   "stress", "prevention", "diagnosis", "prescription",
                   "medicine"],
        },
    }

    def __init__(
        self,
        config_loader: Optional[object] = None,
        max_keywords: int = 10,
        max_key_sentences: int = 5,
        summary_ratio: float = 0.3,
    ) -> None:
        """
        TextAnalyzer 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            max_keywords: 최대 키워드 수
            max_key_sentences: 최대 핵심 문장 수
            summary_ratio: 요약 비율 (원본 대비)
        """
        self.config_loader = config_loader
        self.max_keywords = max_keywords
        self.max_key_sentences = max_key_sentences
        self.summary_ratio = summary_ratio
        self._lock = threading.RLock()

        # 설정 로더에서 값 읽기 (설정 파일이 있는 경우)
        if config_loader is not None:
            try:
                self.max_keywords = config_loader.get_int(
                    "text_analyzer", "max_keywords", 10
                )
                self.max_key_sentences = config_loader.get_int(
                    "text_analyzer", "max_key_sentences", 5
                )
                self.summary_ratio = config_loader.get_float(
                    "text_analyzer", "summary_ratio", 0.3
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 메인 분석 메서드
    # ------------------------------------------------------------------

    def analyze(self, text: str) -> TextAnalysisResult:
        """
        텍스트를 종합 분석한다.

        Args:
            text: 분석할 텍스트

        Returns:
            TextAnalysisResult: 분석 결과
        """
        with self._lock:
            result = TextAnalysisResult(text=text)

            if not text or not text.strip():
                return result

            # 문장 분할
            sentences = self._split_sentences(text)

            # 키워드 추출
            result.keywords = self._extract_keywords(text, sentences)

            # 핵심 문장 추출
            result.key_sentences = self._extract_key_sentences(text, sentences)

            # 요약 생성
            result.summary = self._generate_summary(result.key_sentences)

            # 감정 분석
            result.sentiment = self._analyze_sentiment(text)

            # 주제 분류
            result.topics = self._classify_topics(text)

            return result

    # ------------------------------------------------------------------
    # 키워드 추출
    # ------------------------------------------------------------------

    def _extract_keywords(
        self, text: str, sentences: list[str]
    ) -> list[KeywordScore]:
        """
        키워드를 추출한다.

        단어 빈도 + 위치 가중치 (문서 앞부분에 나온 단어에 가중치)를 사용한다.
        """
        # 한국어/영어 단어로 토큰화 (간단한 휴리스틱)
        words = self._tokenize(text)

        if not words:
            return []

        # 단어 빈도 계산
        word_freq: dict[str, int] = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1

        # 위치 가중치 계산 (문서 앞쪽에 나온 단어에 더 높은 가중치)
        position_weight: dict[str, float] = {}
        total_words = len(words)
        for idx, word in enumerate(words):
            # 위치가 앞에 있을수록 가중치 높음 (0.5 ~ 1.5)
            weight = 1.0 + 0.5 * (1.0 - idx / max(total_words, 1))
            if word not in position_weight:
                position_weight[word] = weight
            else:
                position_weight[word] = max(position_weight[word], weight)

        # TF-IDF 유사도 계산 (문서 내에서는 IDF가 동일하므로 TF만 사용)
        # 위치 가중치를 반영한 점수 계산
        max_freq = max(word_freq.values())
        keyword_scores: list[KeywordScore] = []

        for word, freq in word_freq.items():
            # 불용어 제외
            if self._is_stopword(word):
                continue
            # 너무 짧은 단어 제외
            if len(word) < 2:
                continue

            tf = freq / max_freq
            pos_w = position_weight.get(word, 1.0)
            score = tf * pos_w

            keyword_scores.append(KeywordScore(keyword=word, score=score))

        # 점수 내림차순 정렬
        keyword_scores.sort(key=lambda x: x.score, reverse=True)

        return keyword_scores[: self.max_keywords]

    # ------------------------------------------------------------------
    # 핵심 문장 추출
    # ------------------------------------------------------------------

    def _extract_key_sentences(
        self, text: str, sentences: list[str]
    ) -> list[SentenceScore]:
        """
        핵심 문장을 추출한다.

        TF-IDF 유사도를 기반으로 문장 점수를 매긴다.
        """
        if not sentences:
            return []

        # 모든 단어로 어휘 구축
        all_words = self._tokenize(text)
        word_freq: dict[str, int] = {}
        for word in all_words:
            word_freq[word] = word_freq.get(word, 0) + 1

        max_freq = max(word_freq.values()) if word_freq else 1

        # 문장별 점수 계산
        sentence_scores: list[SentenceScore] = []
        for idx, sentence in enumerate(sentences):
            words = self._tokenize(sentence)
            if not words:
                continue

            # 문장 내 단어 빈도 합계 (정규화)
            sentence_word_freq: dict[str, int] = {}
            for word in words:
                sentence_word_freq[word] = sentence_word_freq.get(word, 0) + 1

            score = 0.0
            for word, count in sentence_word_freq.items():
                if word in word_freq:
                    tf = count / len(words)
                    idf_factor = word_freq[word] / max_freq
                    score += tf * idf_factor

            # 위치 가중치 (앞쪽 문장에 더 높은 가중치)
            position_bonus = 1.0 + 0.3 * (1.0 - idx / max(len(sentences), 1))
            score *= position_bonus

            sentence_scores.append(
                SentenceScore(
                    sentence=sentence.strip(),
                    score=score,
                    position=idx,
                )
            )

        # 점수 내림차순 정렬
        sentence_scores.sort(key=lambda x: x.score, reverse=True)

        # 위치 순서로 재정렬 (요약 가독성을 위해)
        top_sentences = sentence_scores[: self.max_key_sentences]
        top_sentences.sort(key=lambda x: x.position)

        return top_sentences

    # ------------------------------------------------------------------
    # 요약 생성
    # ------------------------------------------------------------------

    def _generate_summary(self, key_sentences: list[SentenceScore]) -> str:
        """
        핵심 문장들을 결합하여 요약을 생성한다.
        """
        if not key_sentences:
            return ""

        summary = " ".join(s.sentence for s in key_sentences)
        return summary

    # ------------------------------------------------------------------
    # 감정 분석
    # ------------------------------------------------------------------

    def _analyze_sentiment(self, text: str) -> SentimentResult:
        """
        감정을 분석한다.

        사전 기반으로 긍정/부정 단어를 세어 감정을 판단한다.
        """
        words = self._tokenize(text.lower())

        positive_found: list[str] = []
        negative_found: list[str] = []

        for word in words:
            if word in self._POSITIVE_WORDS_KO:
                positive_found.append(word)
            elif word in self._NEGATIVE_WORDS_KO:
                negative_found.append(word)

        pos_count = len(positive_found)
        neg_count = len(negative_found)
        total = pos_count + neg_count

        if total == 0:
            return SentimentResult(
                sentiment="neutral",
                score=0.0,
                positive_words=[],
                negative_words=[],
            )

        score = (pos_count - neg_count) / total  # -1.0 ~ 1.0

        if score > 0.1:
            sentiment = "positive"
        elif score < -0.1:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return SentimentResult(
            sentiment=sentiment,
            score=round(score, 3),
            positive_words=positive_found,
            negative_words=negative_found,
        )

    # ------------------------------------------------------------------
    # 주제 분류
    # ------------------------------------------------------------------

    def _classify_topics(self, text: str) -> list[TopicResult]:
        """
        텍스트의 주제를 분류한다.

        사전 정의된 주제 키워드와 매칭하여 confidence를 계산한다.
        """
        text_lower = text.lower()
        results: list[TopicResult] = []

        for topic, lang_keywords in self._TOPIC_KEYWORDS.items():
            matched: list[str] = []

            for lang, keywords in lang_keywords.items():
                for kw in keywords:
                    if kw.lower() in text_lower:
                        matched.append(kw)

            if matched:
                confidence = min(len(matched) / 5.0, 1.0)  # 최대 5개 매칭 시 1.0
                results.append(
                    TopicResult(
                        topic=topic,
                        confidence=round(confidence, 3),
                        matched_keywords=matched,
                    )
                )

        # confidence 내림차순 정렬
        results.sort(key=lambda x: x.confidence, reverse=True)
        return results

    # ------------------------------------------------------------------
    # 유틸리티 메서드
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """
        텍스트를 문장으로 분할한다.
        """
        # 간단한 문장 분할 (마침표, 물음표, 느낌표 기준)
        # 한국어/영어 모두 지원
        sentence_endings = re.compile(r"[.!?…]+[\s\n]+")
        sentences = sentence_endings.split(text)

        # 마지막 문장 처리 (끝에 문장 부호가 없는 경우)
        if sentences and sentences[-1].strip():
            pass  # 이미 포함됨

        # 빈 문장 제거
        sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        텍스트를 단어로 토큰화한다.

        간단한 공백/구두점 기반 토큰화이다.
        """
        # 구두점을 공백으로 대체
        text = re.sub(r"[^\w\s가-힣]", " ", text)
        # 공백으로 분할
        words = text.split()
        # 소문자 변환 (영어 단어 통일)
        words = [w.lower() for w in words]
        return words

    @staticmethod
    def _is_stopword(word: str) -> bool:
        """
        불용어인지 확인한다.
        """
        stopwords_ko = {
            "은", "는", "이", "가", "을", "를", "에", "에서", "로", "으로",
            "와", "과", "의", "도", "만", "부터", "까지", "때문에", "없이",
            "있", "없", "하", "되", "되다", "하다", "있다", "없다",
        }
        stopwords_en = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "can", "can't", "cannot", "in", "on",
            "at", "to", "for", "of", "with", "by", "from", "as", "or", "and",
            "but", "not", "this", "that", "these", "those", "i", "you", "he",
            "she", "it", "we", "they", "what", "who", "when", "where", "why",
            "how", "all", "each", "every", "some", "any", "many", "much",
            "few", "little", "more", "most", "other", "such", "no", "nor",
            "only", "own", "same", "so", "than", "too", "very", "just",
        }
        return word in stopwords_ko or word in stopwords_en