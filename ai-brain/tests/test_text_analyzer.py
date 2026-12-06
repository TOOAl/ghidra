"""
단위 테스트: TextAnalyzer (텍스트 분석기)

검증 항목:
  - 키워드 추출 (단어 빈도 + 위치 가중치)
  - 핵심 문장 추출 (TF-IDF 유사도 기반)
  - 문서 요약 생성
  - 감정 분석 (긍정/부정/중립)
  - 주제 분류 (카테고리 매칭)
  - 전체 분석 파이프라인
  - 빈 텍스트 처리
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.text_analyzer import (
    TextAnalyzer,
    TextAnalysisResult,
    KeywordScore,
    SentenceScore,
    SentimentResult,
    TopicResult,
)


# ---------------------------------------------------------------------------
# 테스트 데이터
# ---------------------------------------------------------------------------

SAMPLE_TEXT_POSITIVE = """
인공지능 기술은 우리 삶에 놀라운 변화를 가져왔습니다.
머신러닝 알고리즘은 데이터를 분석하여 유용한 정보를 제공합니다.
딥러닝 모델은 이미지와 음성을 정확히 인식할 수 있습니다.
이 기술들은 의료, 금융, 교육 등 다양한 분야에서 활용되고 있습니다.
최신 AI 기술은 정말 훌륭하고 놀랍습니다.
"""

SAMPLE_TEXT_NEGATIVE = """
최근 경제 상황이 매우 나쁩니다.
물가가 상승하고 실업률이 증가하고 있습니다.
많은 기업들이 어려움을 겪고 있습니다.
투자자들은 큰 손실을 보고 있습니다.
이 상황은 끔찍하고 형편없습니다.
"""

SAMPLE_TEXT_NEUTRAL = """
오늘은 날씨가 맑습니다.
출근길에 커피 한 잔을 마셨습니다.
회사에서 회의를 진행했습니다.
집에 돌아와서 책을 읽었습니다.
내일은 휴일입니다.
"""

SAMPLE_TEXT_TECH = """
파이썬 프로그래밍 언어로 소프트웨어를 개발합니다.
머신러닝 모델을 훈련시키고 데이터를 분석합니다.
클라우드 서버에 애플리케이션을 배포합니다.
데이터베이스에 쿼리를 실행하여 정보를 조회합니다.
"""


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_analyzer_instantiation():
    """TextAnalyzer 정상 인스턴스화."""
    analyzer = TextAnalyzer()
    assert analyzer is not None
    assert analyzer.max_keywords == 10
    assert analyzer.max_key_sentences == 5
    assert analyzer.summary_ratio == 0.3


def test_analyzer_with_config_loader():
    """설정 로더와 함께 인스턴스화."""
    config = {
        "version": "1.0.0",
        "text_analyzer": {
            "max_keywords": 20,
            "max_key_sentences": 8,
            "summary_ratio": 0.5,
        },
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        analyzer = TextAnalyzer(config_loader=loader)
        assert analyzer.max_keywords == 20
        assert analyzer.max_key_sentences == 8
        assert analyzer.summary_ratio == 0.5
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 키워드 추출
# ---------------------------------------------------------------------------


def test_extract_keywords():
    """키워드 추출."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_TECH)

    assert len(result.keywords) > 0
    assert all(isinstance(k, KeywordScore) for k in result.keywords)
    assert all(k.score > 0 for k in result.keywords)

    # 상위 키워드가 점수 내림차순 정렬되어야 함
    scores = [k.score for k in result.keywords]
    assert scores == sorted(scores, reverse=True)


def test_extract_keywords_limit():
    """최대 키워드 수 제한."""
    analyzer = TextAnalyzer(max_keywords=3)
    result = analyzer.analyze(SAMPLE_TEXT_TECH)
    assert len(result.keywords) <= 3


def test_extract_keywords_no_stopwords():
    """불용어가 제외되어야 함."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze("the is are was were be been in on at to for of with by")

    # 불용어만 있는 텍스트는 키워드가 거의 없거나 없어야 함
    assert len(result.keywords) <= 2


# ---------------------------------------------------------------------------
# 테스트: 핵심 문장 추출
# ---------------------------------------------------------------------------


def test_extract_key_sentences():
    """핵심 문장 추출."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_POSITIVE)

    assert len(result.key_sentences) > 0
    assert all(isinstance(s, SentenceScore) for s in result.key_sentences)
    assert all(s.score > 0 for s in result.key_sentences)


def test_extract_key_sentences_position_order():
    """핵심 문장이 위치 순서대로 정렬되어야 함."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_POSITIVE)

    positions = [s.position for s in result.key_sentences]
    assert positions == sorted(positions)


# ---------------------------------------------------------------------------
# 테스트: 요약 생성
# ---------------------------------------------------------------------------


def test_generate_summary():
    """요약 생성."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_POSITIVE)

    assert result.summary != ""
    assert len(result.summary) < len(SAMPLE_TEXT_POSITIVE)
    # 요약에 핵심 문장이 포함되어야 함
    for s in result.key_sentences:
        assert s.sentence in result.summary


# ---------------------------------------------------------------------------
# 테스트: 감정 분석
# ---------------------------------------------------------------------------


def test_sentiment_positive():
    """긍정 감정 분석."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_POSITIVE)

    assert result.sentiment.sentiment in ("positive", "neutral")
    assert result.sentiment.score >= -1.0
    assert result.sentiment.score <= 1.0


def test_sentiment_negative():
    """부정 감정 분석."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_NEGATIVE)

    assert result.sentiment.sentiment in ("negative", "neutral")
    assert isinstance(result.sentiment.positive_words, list)
    assert isinstance(result.sentiment.negative_words, list)


def test_sentiment_neutral():
    """중립 감정 분석."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_NEUTRAL)

    assert result.sentiment.sentiment == "neutral"
    assert result.sentiment.score == 0.0


def test_sentiment_empty():
    """빈 텍스트 감정 분석."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze("")

    assert result.sentiment.sentiment == "neutral"
    assert result.sentiment.score == 0.0


# ---------------------------------------------------------------------------
# 테스트: 주제 분류
# ---------------------------------------------------------------------------


def test_classify_topics_tech():
    """기술 주제 분류."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_TECH)

    tech_topics = [t for t in result.topics if t.topic == "기술"]
    assert len(tech_topics) > 0
    assert tech_topics[0].confidence > 0
    assert len(tech_topics[0].matched_keywords) > 0


def test_classify_topics_multiple():
    """다중 주제 분류."""
    text = "인공지능과 경제 데이터 분석을 통한 건강 관리 시스템입니다."
    analyzer = TextAnalyzer()
    result = analyzer.analyze(text)

    assert len(result.topics) > 0
    # confidence 내림차순 정렬 확인
    confidences = [t.confidence for t in result.topics]
    assert confidences == sorted(confidences, reverse=True)


# ---------------------------------------------------------------------------
# 테스트: 전체 분석 파이프라인
# ---------------------------------------------------------------------------


def test_full_analysis_pipeline():
    """전체 분석 파이프라인."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze(SAMPLE_TEXT_POSITIVE)

    assert result.text == SAMPLE_TEXT_POSITIVE
    assert isinstance(result.keywords, list)
    assert isinstance(result.key_sentences, list)
    assert isinstance(result.summary, str)
    assert isinstance(result.sentiment, SentimentResult)
    assert isinstance(result.topics, list)


def test_full_analysis_empty_text():
    """빈 텍스트 전체 분석."""
    analyzer = TextAnalyzer()
    result = analyzer.analyze("")

    assert result.text == ""
    assert result.keywords == []
    assert result.key_sentences == []
    assert result.summary == ""
    assert result.sentiment.sentiment == "neutral"
    assert result.topics == []


# ---------------------------------------------------------------------------
# 테스트: 데이터 클래스
# ---------------------------------------------------------------------------


def test_keyword_score_creation():
    """KeywordScore 데이터 클래스 생성."""
    kw = KeywordScore(keyword="테스트", score=0.95)
    assert kw.keyword == "테스트"
    assert kw.score == 0.95


def test_sentence_score_creation():
    """SentenceScore 데이터 클래스 생성."""
    ss = SentenceScore(sentence="테스트 문장.", score=0.8, position=2)
    assert ss.sentence == "테스트 문장."
    assert ss.score == 0.8
    assert ss.position == 2


def test_sentiment_result_creation():
    """SentimentResult 데이터 클래스 생성."""
    sr = SentimentResult(
        sentiment="positive",
        score=0.8,
        positive_words=["좋다", "훌륭"],
        negative_words=[],
    )
    assert sr.sentiment == "positive"
    assert sr.score == 0.8
    assert sr.positive_words == ["좋다", "훌륭"]


def test_topic_result_creation():
    """TopicResult 데이터 클래스 생성."""
    tr = TopicResult(
        topic="기술",
        confidence=0.8,
        matched_keywords=["프로그래밍", "코드"],
    )
    assert tr.topic == "기술"
    assert tr.confidence == 0.8
    assert tr.matched_keywords == ["프로그래밍", "코드"]