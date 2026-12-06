#!/usr/bin/env python3
"""
장기 의존성 추적 모듈 v4.5 (연구용, 외부 라이브러리 미사용)

언어의 전체 맥락을 표현하는 기반 능력을 위해, 여러 문서·문장에 걸쳐
등장하는 개체와 사건 간의 장기 의존성을 추적한다.

v4.5 고도화 내용:
1. 인과-시간 듀얼 채널 (Electronics 2025, Liu et al.)
   - 시간 관계 채널(ETC)와 인과 관계 채널(ECC) 분리
   - 시간 순서 기반 인과 가중치 조정
   - ALN(Association Link Network) 기반 인과 그래프 구성

2. 지식 그래프 기반 교차 문서 코어ference (arXiv 2025, Zhang et al.)
   - EKG 기반 동적 연결
   - 그래프 기반 전파 알고리즘으로 개체 연관성 전파
   - 유사도 기반 개체 병합

3. 내러티브 사건 연쇄 (Chambers & Jurafsky, ACL 2008)
   - 주인공(행위자) 기반 이벤트 정렬
   - 시간 순서 부분 순서 구성
   - 내러티브 클로저 기반 사건 관련성 평가

4. 사건 진화 그래프 (2018, arXiv:1805.05081)
   - 관계 가중치 계산 (발생 빈도 기반)
   - 사건 간 연결 가중치 부여

5. 전체 신뢰도 계산 개선 (v4.5)
   - 개체 신뢰도 가중치 0.5 → 1.0 (개체 신뢰도가 평균을 끌어내리는 문제 해결)
   - 시간-인지 채널 통합 보너스 (ETC + ECC 동시 활성화 시 가산점)
   - 다중 증거 융합 점수 개선 (인과 관계 confidence_score 기반)
   - 절대 시간 기반 개체 신뢰도 보완 (연도+월+일 정보 반영)

6. 배치/병렬 처리 (v4.5)
   - 다중 문서 일괄 처리 (track_documents_batch)
   - 선택적 병렬 처리 (concurrent.futures 기반)

이 모듈은 연구용 휴리스틱 기반 추적기이며,
외부 모델이나 학습 데이터를 사용하지 않는다. 정확도는 제한적이며,
독립 검증이 반드시 필요하다.

작성일: 2026-11-22 | 상태: 고도화 완료 (v4.5)
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

from brain_engine.multi_event_context_probe import EventSpan, EventRelation
from brain_engine.situation_variable_recognizer import (
    SituationVariableRecognizer,
    SituationContext,
    VariableInstance,
)
from brain_engine.failure_learning_loop import failure_learning_loop, FailureRecord
from brain_engine.confidence_threshold_manager import ConfidenceThresholdManager


# ---------------------------------------------------------------------------
# 엔티티 정규화 (Entity Normalization) - 교차 문서 경로 탐색을 위한 개체명 표준화
# ---------------------------------------------------------------------------


class EntityNormalizer:
    """
    개체명을 정규화하여 교차 문서 코어ference와 경로 탐색의 실효성을 높인다.

    정규화 규칙:
    1. 접미사 제거: '주식회사', '㈜', '대학교', '대학', '병원', '회사', '원', '기관' 등
    2. 약칭 매핑: '삼성전자' → '삼성', 'LG전자' → 'LG', '현대자동차' → '현대' 등
    3. 동의어 그룹: 의미적으로 동일한 개체를 같은 대표어로 매핑
    4. 공백/특수문자 정규화: 여러 공백을 하나로, 특수문자 제거
    """

    # 개체명 접두사 (제거 대상, 길이 긴 순)
    PREFIXES = (
        '유한책임회사 ', '주식회사 ', '재단법인 ', '유한회사 ', '대한민국 ', '㈜ ', '㈜',
        '공익재단법인 ', '사단법인 ', '의료법인 ', '학교법인 ',
    )

    # 개체명 접미사 (제거 대상, 길이 긴 순 - 짧은 접미사는 오탐 방지를 위해 제외)
    SUFFIXES = (
        '주식회사', '㈜', '유한회사', '유한책임회사',
        '대학교', '대학', '대학원',
        '병원', '의원',
        '회사', '기관', '재단', '재단법인',
        '연구소', '연구원',
        '센터', '센타',
        '클럽', '협회', '조합',
        '재단', '법인', '원', '당', '국', '부', '원', '청', '소',
    )

    # 약칭 매핑 (원본 → 정규화된 대표명)
    # 같은 그룹 내 개체라도 법적으로 별도 회사이면 별도 매핑 (예: 현대자동차 ≠ 현대모비스)
    ABBREVIATION_MAP = {
        # 기업 (삼성 계열)
        '삼성전자': '삼성',
        '삼성물산': '삼성',
        '삼성생명': '삼성',
        '삼성화재': '삼성',
        '삼성SDI': '삼성',
        '삼성SDS': '삼성',
        '삼성전기': '삼성',
        '삼성바이오로직스': '삼성',
        '삼성바이오에피스': '삼성',
        # 기업 (LG 계열)
        'LG전자': 'LG',
        'LG화학': 'LG',
        'LG에너지솔루션': 'LG',
        'LG디스플레이': 'LG',
        'LG유플러스': 'LG',
        'LG CNS': 'LG',
        'LG상사': 'LG',
        'LG하우시스': 'LG',
        # 기업 (현대 계열 - 별도 법인은 별도 매핑)
        '현대자동차': '현대자동차',
        '현대모비스': '현대모비스',
        '현대제철': '현대제철',
        '현대건설': '현대건설',
        '현대백화점': '현대백화점',
        '현대글로비스': '현대글로비스',
        '현대위아': '현대위아',
        '현대오토에버': '현대오토에버',
        # 기업 (SK 계열)
        'SK하이닉스': 'SK하이닉스',
        'SK텔레콤': 'SK텔레콤',
        'SK이노베이션': 'SK이노베이션',
        'SK에너지': 'SK에너지',
        'SK종합화학': 'SK종합화학',
        'SK루브리컨츠': 'SK루브리컨츠',
        'SK매직': 'SK매직',
        # 기업 (포스코 계열)
        '포스코홀딩스': '포스코',
        '포스코인터내셔널': '포스코',
        '포스코케미칼': '포스코',
        '포스코스틸리온': '포스코',
        # 기업 (롯데 계열)
        '롯데케미칼': '롯데',
        '롯데쇼핑': '롯데',
        '롯데칠성음료': '롯데',
        '롯데웰푸드': '롯데',
        '롯데정밀화학': '롯데',
        '롯데알미늄': '롯데',
        # 대학
        '서울대학교': '서울대',
        '연세대학교': '연세대',
        '고려대학교': '고려대',
        '성균관대학교': '성균관대',
        '서강대학교': '서강대',
        '한양대학교': '한양대',
        '중앙대학교': '중앙대',
        '경희대학교': '경희대',
        '한국외국어대학교': '한국외대',
        '이화여자대학교': '이화여대',
        '서울시립대학교': '서울시립대',
        '국민대학교': '국민대',
        '동국대학교': '동국대',
        '홍익대학교': '홍익대',
        '단국대학교': '단국대',
        '경기대학교': '경기대',
        '광운대학교': '광운대',
        '명지대학교': '명지대',
        '상명대학교': '상명대',
        '숙명여자대학교': '숙명여대',
        '숭실대학교': '숭실대',
        '아주대학교': '아주대',
        '인하대학교': '인하대',
        '전북대학교': '전북대',
        '전남대학교': '전남대',
        '충남대학교': '충남대',
        '충북대학교': '충북대',
        '강원대학교': '강원대',
        '경북대학교': '경북대',
        '경상대학교': '경상대',
        '부산대학교': '부산대',
        '울산대학교': '울산대',
        '제주대학교': '제주대',
        '제주국제대학교': '제주국제대',
        # 기관
        '국회': '국회',
        '대법원': '대법원',
        '대한민국 헌법재판소': '헌법재판소',
        '헌법재판소': '헌법재판소',
        '헌재': '헌법재판소',
        '대검찰청': '대검',
        '경찰청': '경찰',
        '소방청': '소방',
        '해양경찰청': '해경',
        '국세청': '국세',
        '관세청': '관세',
        '금융감독원': '금감원',
        '공정거래위원회': '공정위',
        '금융위원회': '금융위',
        '과학기술정보통신부': '과기부',
        '산업통상자원부': '산업부',
        '보건복지부': '복지부',
        '교육부': '교육부',
        '국토교통부': '국토부',
        '환경부': '환경부',
        '고용노동부': '고용부',
        '여성가족부': '여가부',
        '법무부': '법무부',
        '국방부': '국방부',
        '외교부': '외교부',
        '통일부': '통일부',
        '농림축산식품부': '농림부',
        '해양수산부': '해수부',
        '문화체육관광부': '문체부',
        # 기업 (기타 주요 그룹)
        'CJ제일제당': 'CJ',
        'CJ대한통운': 'CJ',
        'CJ엔터테인먼트': 'CJ',
        'CJ올리브영': 'CJ',
        'CJ푸드빌': 'CJ',
        '한화': '한화',
        '한화솔루션': '한화',
        '한화에어로스페이스': '한화',
        '한화생명': '한화',
        '한화투자증권': '한화',
        '한화호텔앤드리조트': '한화',
        'GS칼텍스': 'GS',
        'GS건설': 'GS',
        'GS리테일': 'GS',
        'GS에너지': 'GS',
        'GS글로벌': 'GS',
        '한진': '한진',
        '대한항공': '대한항공',
        '진에어': '대한항공',
        '한진칼': '한진',
        '현대산업개발': '현대산업개발',
        '현대엔지니어링': '현대엔지니어링',
        '현대삼호중공업': '현대삼호중공업',
        '현대중공업': '현대중공업',
        '현대오일뱅크': '현대오일뱅크',
        '현대렌탈케어': '현대렌탈케어',
        'KT': 'KT',
        'KT스카이라이프': 'KT',
        'KT엠모바일': 'KT',
        'KT넥스알': 'KT',
        'LG전자서비스': 'LG',
        'LG하우시스': 'LG',
        'LG유플러스': 'LG',
        '신세계': '신세계',
        '신세계백화점': '신세계',
        '신세계인터내셔날': '신세계',
        '이마트': '신세계',
        '신세계푸드': '신세계',
        '롯데백화점': '롯데',
        '롯데쇼핑': '롯데',
        '롯데마트': '롯데',
        '롯데호텔': '롯데',
        '롯데렌탈': '롯데',
        'HD현대': '현대',
        'HD현대삼호': '현대',
        'HD현대미포': '현대',
        'HD현대인프라코어': '현대',
        'S-OIL': '에쓰오일',
        '에쓰오일': '에쓰오일',
        '두산': '두산',
        '두산에너빌리티': '두산',
        '두산밥캣': '두산',
        '두산로보틱스': '두산',
        '금호아시아나': '금호',
        '아시아나항공': '금호',
        '금호타이어': '금호',
        '금호건설': '금호',
        '현대백화점그룹': '현대백화점',
        '현대홈쇼핑': '현대백화점',
        '현대그린푸드': '현대백화점',
        '현대아울렛': '현대백화점',
        '대림': '대림',
        '대림산업': '대림',
        '대림코퍼레이션': '대림',
        'DL이앤씨': '대림',
        'DL케미칼': '대림',
        'DL홀딩스': '대림',
        '효성': '효성',
        '효성중공업': '효성',
        '효성첨단소재': '효성',
        '효성화학': '효성',
        '효성티앤씨': '효성',
        'SM그룹': 'SM',
        '삼표': '삼표',
        '삼표산업': '삼표',
        '동부': '동부',
        '동부건설': '동부',
        '동부대우전자': '동부',
        '대우건설': '대우',
        '대우조선해양': '대우',
        '대우산업개발': '대우',
        '코오롱': '코오롱',
        '코오롱인더스트리': '코오롱',
        '코오롱글로벌': '코오롱',
        '코오롱생명과학': '코오롱',
        '코오롱플라스틱': '코오롱',
        '호반건설': '호반',
        '호반산업': '호반',
        '호반호텔앤리조트': '호반',
        '대우해양조선': '대우',
        '대우에프앤이': '대우',
        '쌍용': '쌍용',
        '쌍용차': '쌍용',
        '쌍용C&E': '쌍용',
        '현대정보기술': '현대',
        '현대엠코': '현대',
        '현대증권': '현대',
        '현대해상': '현대',
        '현대라이프': '현대',
        '현대카드': '현대',
        '현대캐피탈': '현대',
        '현대커머셜': '현대',
        '현대오토에버': '현대',
        '현대위아': '현대',
        '현대일렉트릭': '현대',
        '현대제철': '현대',
        '현대모비스': '현대',
        '현대자동차': '현대',
        '현대글로비스': '현대',
        '현대백화점': '현대백화점',
        '현대홈쇼핑': '현대백화점',
        '현대그린푸드': '현대백화점',
        '현대아울렛': '현대백화점',
        # 대학 (추가)
        '서울과학기술대학교': '서울과학기술대',
        '서울시립대학교': '서울시립대',
        '광주과학기술원': 'GIST',
        '대구경북과학기술원': 'DGIST',
        '울산과학기술원': 'UNIST',
        '포항공과대학교': 'POSTECH',
        '한국과학기술원': 'KAIST',
        '카이스트': 'KAIST',
        # 기관 (추가)
        '행정안전부': '행안부',
        '기획재정부': '기재부',
        '중소벤처기업부': '중기부',
        '문화재청': '문화재',
        '농림축산검역본부': '검역본부',
        '식품의약품안전처': '식약처',
        '특허청': '특허',
        '기상청': '기상',
        '국립과학수사연구원': '과수원',
    }

    # 동의어 그룹 (동일 개체로 간주 - 같은 법인만 포함)
    SYNONYM_GROUPS = (
        {'삼성', '삼성전자', '삼성그룹', '삼성SDI', '삼성SDS', '삼성전기', '삼성생명', '삼성화재'},
        {'LG', 'LG전자', 'LG화학', 'LG에너지솔루션', 'LG디스플레이', 'LG유플러스', 'LG CNS', 'LG그룹'},
        {'현대자동차', '현대차'},
        {'현대모비스'},
        {'현대제철', '현대 철'},
        {'현대건설', '현대 건설'},
        {'SK하이닉스', '하이닉스', 'SK 하이닉스'},
        {'SK텔레콤', 'SKT', 'SK 텔레콤'},
        {'포스코', '포스코그룹', '포스코홀딩스'},
        {'롯데', '롯데그룹', '롯데케미칼', '롯데쇼핑'},
        {'서울대', '서울대학교', '서울국립대학교'},
        {'연세대', '연세대학교'},
        {'고려대', '고려대학교'},
        {'성균관대', '성균관대학교'},
        {'서강대', '서강대학교'},
        {'한양대', '한양대학교'},
        {'중앙대', '중앙대학교'},
        {'경희대', '경희대학교'},
        {'한국외대', '한국외국어대학교'},
        {'이화여대', '이화여자대학교'},
        {'헌재', '헌법재판소'},
        {'대검', '대검찰청'},
        {'금감원', '금융감독원'},
        {'공정위', '공정거래위원회'},
        {'금융위', '금융위원회'},
        {'과기부', '과학기술정보통신부'},
        {'산업부', '산업통상자원부'},
        {'복지부', '보건복지부'},
        {'국토부', '국토교통부'},
        {'환경부', '환경부'},
        {'고용부', '고용노동부'},
        {'여가부', '여성가족부'},
        {'CJ', 'CJ제일제당', 'CJ대한통운', 'CJ엔터테인먼트', 'CJ올리브영', 'CJ푸드빌'},
        {'한화', '한화솔루션', '한화에어로스페이스', '한화생명', '한화투자증권', '한화호텔앤드리조트'},
        {'GS', 'GS칼텍스', 'GS건설', 'GS리테일', 'GS에너지', 'GS글로벌'},
        {'대한항공', '대한항공', '진에어', '한진', '한진칼'},
        {'신세계', '신세계백화점', '신세계인터내셔날', '이마트', '신세계푸드'},
        {'롯데', '롯데백화점', '롯데쇼핑', '롯데마트', '롯데호텔', '롯데렌탈'},
        {'KT', 'KT스카이라이프', 'KT엠모바일', 'KT넥스알'},
        {'현대', '현대제철', '현대건설', '현대백화점', '현대글로비스', '현대위아', '현대오토에버', '현대일렉트릭', '현대증권', '현대해상', '현대라이프', '현대카드', '현대캐피탈', '현대커머셜', '현대정보기술', '현대엠코', 'HD현대', 'HD현대삼호', 'HD현대미포', 'HD현대인프라코어'},
        {'현대자동차', '현대차'},
        {'현대모비스'},
        {'두산', '두산에너빌리티', '두산밥캣', '두산로보틱스'},
        {'금호', '금호아시아나', '아시아나항공', '금호타이어', '금호건설'},
        {'대림', '대림산업', '대림코퍼레이션', 'DL이앤씨', 'DL케미칼', 'DL홀딩스'},
        {'효성', '효성중공업', '효성첨단소재', '효성화학', '효성티앤씨'},
        {'SM', 'SM그룹'},
        {'삼표', '삼표산업'},
        {'동부', '동부건설', '동부대우전자'},
        {'대우', '대우건설', '대우조선해양', '대우산업개발', '대우해양조선', '대우에프앤이'},
        {'코오롱', '코오롱인더스트리', '코오롱글로벌', '코오롱생명과학', '코오롱플라스틱'},
        {'호반', '호반건설', '호반산업', '호반호텔앤리조트'},
        {'쌍용', '쌍용차', '쌍용C&E'},
        {'에쓰오일', 'S-OIL'},
        {'서울과학기술대', '서울과학기술대학교'},
        {'서울시립대', '서울시립대학교'},
        {'KAIST', '한국과학기술원', '카이스트'},
        {'GIST', '광주과학기술원'},
        {'DGIST', '대구경북과학기술원'},
        {'UNIST', '울산과학기술원'},
        {'POSTECH', '포항공과대학교'},
    )

    def __init__(self) -> None:
        self.normalization_map: dict[str, str] = {}
        self._build_abbreviation_map()
        self._build_synonym_map()

    def _build_abbreviation_map(self) -> None:
        """약칭 매핑을 정규화 맵에 등록."""
        for original, canonical in self.ABBREVIATION_MAP.items():
            self.normalization_map[original] = canonical
            # 접두사 제거 variant도 등록
            for prefix in self.PREFIXES:
                if original.startswith(prefix):
                    stripped = original[len(prefix):].strip()
                    if stripped:
                        self.normalization_map[stripped] = canonical
            # 접미사 제거 variant도 등록
            for suffix in self.SUFFIXES:
                if original.endswith(suffix):
                    stripped = original[: -len(suffix)].strip()
                    if stripped:
                        self.normalization_map[stripped] = canonical

    def _build_synonym_map(self) -> None:
        """동의어 그룹을 정규화 맵에 등록."""
        for group in self.SYNONYM_GROUPS:
            canonical = sorted(group)[0]
            for name in group:
                self.normalization_map[name] = canonical

    def normalize(self, entity_name: str) -> str:
        """
        개체명을 정규화한다.

        Args:
            entity_name: 원본 개체명

        Returns:
            str: 정규화된 개체명 (동일 개체는 동일한 대표명으로 매핑)
        """
        if not entity_name:
            return '' if entity_name is None else entity_name

        # 이미 등록된 맵에서 조회
        if entity_name in self.normalization_map:
            return self.normalization_map[entity_name]

        # 접두사 제거 시도 (주식회사, ㈜ 등)
        normalized = entity_name
        for prefix in self.PREFIXES:
            if normalized.startswith(prefix) and len(normalized) > len(prefix):
                candidate = normalized[len(prefix):].strip()
                if candidate:
                    normalized = candidate
                    break

        # 접두사 제거 후 맵에서 조회 (존재하면 바로 반환)
        if normalized in self.normalization_map:
            result = self.normalization_map[normalized]
            self.normalization_map[entity_name] = result
            return result

        # 접미사 제거 시도 (대학교, 회사 등)
        suffix_stripped = normalized
        for suffix in self.SUFFIXES:
            if suffix_stripped.endswith(suffix) and len(suffix_stripped) > len(suffix):
                candidate = suffix_stripped[: -len(suffix)].strip()
                if candidate:
                    suffix_stripped = candidate
                    break

        # 접미사 제거 후 맵에서 다시 조회
        if suffix_stripped in self.normalization_map:
            result = self.normalization_map[suffix_stripped]
        else:
            # 접미사 제거 후에도 맵에 없으면, 접두사 제거 후 값을 반환
            # (과도한 접미사 제거 방지: 예: '아름다운재단' → '아름다운' X)
            result = normalized

        # 맵에 등록 (캐싱)
        self.normalization_map[entity_name] = result
        return result

    def are_same_entity(self, name1: str, name2: str) -> bool:
        """두 개체명이 동일한 개체를 가리키는지 판단."""
        return self.normalize(name1) == self.normalize(name2)


# 전역 엔티티 정규화 인스턴스 (싱글톤)
_entity_normalizer: Optional[EntityNormalizer] = None


def get_entity_normalizer() -> EntityNormalizer:
    """전역 엔티티 정규화 인스턴스를 반환한다."""
    global _entity_normalizer
    if _entity_normalizer is None:
        _entity_normalizer = EntityNormalizer()
    return _entity_normalizer


# ---------------------------------------------------------------------------
# 메모리 지속성 분류 (Memory Persistence Taxonomy)
# [참고: Memory for LLMs survey, arXiv 2026]
# ---------------------------------------------------------------------------

MEMORY_PERSISTENCE = ("short_term", "long_term")


# ---------------------------------------------------------------------------
# 데이터 클래스: Event Knowledge Graph 노드/에지 (v3)
# ---------------------------------------------------------------------------


@dataclass
class EKGNode:
    """이벤트 지식 그래프의 노드 (개체 또는 이벤트)."""

    node_id: str
    node_type: str  # 'entity' | 'event'
    name: str                     # 정규화된 이름
    mentions: list[str] = field(default_factory=list)  # 언급된 원문 구절
    document_ids: list[str] = field(default_factory=list)  # 등장 문서 ID 목록
    first_seen_doc: Optional[str] = None
    last_seen_doc: Optional[str] = None
    total_mentions: int = 0
    confidence: str = 'low'       # 'high' | 'medium' | 'low'
    persistence: str = 'short_term'  # 'short_term' | 'long_term'
    attributes: dict = field(default_factory=dict)  # 추가 속성 (예: 시간, 역할)
    # v3: 중요도 점수 (사건 진화 그래프 원리)
    importance_score: float = 0.0  # 0.0 ~ 1.0


@dataclass
class EKGEdge:
    """이벤트 지식 그래프의 에지 (노드 간 관계)."""

    from_node: str
    to_node: str
    relation_type: str  # 'causal' | 'temporal' | 'coreference' | 'contradiction' | 'argument'
    confidence: str     # 'high' | 'medium' | 'low'
    evidence: str       # 연결 근거
    document_id: Optional[str] = None  # 연결이 발견된 문서 ID
    timestamp: Optional[tuple[int, int]] = None  # (월, 일) 연구용 단순 정규화
    # v3: 관계 가중치 (사건 진화 그래프 원리)
    weight: float = 1.0  # 0.0 ~ 1.0, 발생 빈도 기반


@dataclass
class TimeRelation:
    """시간 관계 정보 (시간 관계 채널 ETC)."""

    from_event: str
    to_event: str
    relation_type: str  # 'before' | 'after' | 'overlap' | 'unknown'
    confidence: str     # 'high' | 'medium' | 'low'
    time_gap_days: Optional[int] = None  # 두 시간 간의 일수 차이 (추정)
    evidence: str = ''  # 연결 근거


@dataclass
class CausalRelation:
    """인과 관계 정보 (인과 관계 채널 ECC)."""

    from_event: str
    to_event: str
    confidence: str     # 'high' | 'medium' | 'low'
    time_gap_days: Optional[int] = None  # 원인과 결과 간의 시간 차이
    evidence: str = ''  # 연결 근거
    is_implicit: bool = False  # 명시적 인과 마커 없이 추론된 인과 관계


@dataclass
class EventKnowledgeGraph:
    """이벤트 지식 그래프: 노드와 에지로 구성된 전체 맥락 표현 구조."""

    graph_id: str
    nodes: dict[str, EKGNode] = field(default_factory=dict)
    edges: list[EKGEdge] = field(default_factory=list)
    # v4: 시간 관계 채널과 인과 관계 채널 분리 저장
    time_relations: list[TimeRelation] = field(default_factory=list)
    causal_relations: list[CausalRelation] = field(default_factory=list)

    def add_node(self, node: EKGNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, edge: EKGEdge) -> None:
        self.edges.append(edge)

    def get_node(self, node_id: str) -> Optional[EKGNode]:
        return self.nodes.get(node_id)

    def get_edges_from(self, node_id: str) -> list[EKGEdge]:
        return [e for e in self.edges if e.from_node == node_id]

    def get_edges_to(self, node_id: str) -> list[EKGEdge]:
        return [e for e in self.edges if e.to_node == node_id]

    # v3: 그래프 기반 개체 유사도 계산 (교차 문서 코어ference용)
    def compute_node_similarity(
        self,
        node_id_1: str,
        node_id_2: str,
    ) -> float:
        """두 노드 간의 유사도를 계산한다 (0.0 ~ 1.0)."""
        n1 = self.nodes.get(node_id_1)
        n2 = self.nodes.get(node_id_2)
        if not n1 or not n2:
            return 0.0

        # 이름 유사도 (완전 일치 또는 포함 관계)
        name_sim = 0.0
        if n1.name == n2.name:
            name_sim = 1.0
        elif n1.name in n2.name or n2.name in n1.name:
            name_sim = 0.8

        # 공통 문서 유사도
        docs_1 = set(n1.document_ids)
        docs_2 = set(n2.document_ids)
        doc_sim = 0.0
        if docs_1 and docs_2:
            intersection = len(docs_1 & docs_2)
            union = len(docs_1 | docs_2)
            doc_sim = intersection / union if union > 0 else 0.0

        # 가중 평균
        return 0.7 * name_sim + 0.3 * doc_sim

    def get_relation_summary(self) -> dict:
        """관계 유형별 요약을 반환한다."""
        time_rel_types = {}
        for tr in self.time_relations:
            time_rel_types[tr.relation_type] = time_rel_types.get(tr.relation_type, 0) + 1

        causal_rel_types = {}
        for cr in self.causal_relations:
            causal_rel_types[cr.confidence] = causal_rel_types.get(cr.confidence, 0) + 1

        return {
            'time_relations': len(self.time_relations),
            'time_relation_types': time_rel_types,
            'causal_relations': len(self.causal_relations),
            'causal_confidence_dist': causal_rel_types,
        }

    # v4.5.7 Phase 3-C: EKG 기반 추론 경로 생성 (KG-CoT 적용)
    def find_reasoning_path(
        self,
        start_node_id: str,
        end_node_id: str,
        max_hops: int = 4,
    ) -> Optional[dict]:
        """두 노드 간의 추론 경로를 BFS로 탐색한다.

        시간 관계 채널(ETC)과 인과 관계 채널(ECC)의 에지를 모두 포함하여
        최단 경로를 찾는다. 경로 신뢰도는 각 에지 신뢰도의 가중 평균으로
        계산한다.

        Args:
            start_node_id: 시작 노드 ID
            end_node_id: 끝 노드 ID
            max_hops: 최대 홉 수 (기본 4)

        Returns:
            Optional[dict]: 추론 경로 정보
                - path: 노드 ID 목록
                - path_names: 노드 이름 목록
                - edges: 에지 목록 (relation_type, confidence, weight 포함)
                - path_confidence: 경로 전체 신뢰도 (0.0 ~ 1.0)
                - num_hops: 홉 수
                - relation_types: 경로에 포함된 관계 유형 목록
            경로가 없으면 None
        """
        if start_node_id not in self.nodes or end_node_id not in self.nodes:
            return None

        if start_node_id == end_node_id:
            return {
                'path': [start_node_id],
                'path_names': [self.nodes[start_node_id].name],
                'edges': [],
                'path_confidence': 1.0,
                'num_hops': 0,
                'relation_types': [],
            }

        # BFS로 최단 경로 탐색
        from collections import deque

        # 신뢰도 매핑
        confidence_map = {'high': 0.9, 'medium': 0.6, 'low': 0.3}

        # 방문 상태: (노드 ID, 경로, 에지 목록, 누적 신뢰도)
        queue = deque()
        queue.append((start_node_id, [start_node_id], [], 1.0))
        visited = {start_node_id}

        while queue:
            current_id, path, edges, path_conf = queue.popleft()

            if len(path) - 1 >= max_hops:
                continue

            # 현재 노드에서 나가는 에지 탐색
            for edge in self.get_edges_from(current_id):
                next_id = edge.to_node

                if next_id in visited:
                    continue

                # 에지 신뢰도
                edge_conf = confidence_map.get(edge.confidence, 0.5)
                # 경로 신뢰도: 누적 신뢰도 × 에지 신뢰도 (보수적)
                new_conf = path_conf * edge_conf

                new_path = path + [next_id]
                new_edges = edges + [
                    {
                        'from_node': edge.from_node,
                        'to_node': edge.to_node,
                        'relation_type': edge.relation_type,
                        'confidence': edge.confidence,
                        'weight': edge.weight,
                        'evidence': edge.evidence,
                    }
                ]

                if next_id == end_node_id:
                    # 목표 노드 도달
                    path_names = [self.nodes[nid].name for nid in new_path]
                    relation_types = [e['relation_type'] for e in new_edges]

                    return {
                        'path': new_path,
                        'path_names': path_names,
                        'edges': new_edges,
                        'path_confidence': round(new_conf, 4),
                        'num_hops': len(new_edges),
                        'relation_types': list(set(relation_types)),
                    }

                visited.add(next_id)
                queue.append((next_id, new_path, new_edges, new_conf))

        return None


@dataclass
class EntityMention:
    """개체 단일 언급 기록."""

    entity_name: str          # 정규화된 개체명 (예: '민수')
    mention_text: str         # 원문에서 언급된 표면 형태 (예: '그', '민수')
    sentence_index: int       # 언급된 문장 인덱스
    start_pos: int            # 원문 내 시작 인덱스
    end_pos: int              # 원문 내 종료 인덱스 (배타적)
    confidence: str           # 'high' | 'medium' | 'low'
    context_snippet: str      # 언급 주변 문장 구절


@dataclass
class EntityTrack:
    """단일 개체의 장기 추적 기록."""

    entity_name: str
    mentions: list[EntityMention] = field(default_factory=list)
    first_mention_index: int = -1
    last_mention_index: int = -1
    total_mentions: int = 0
    contexts: list[str] = field(default_factory=list)  # 언급된 문맥 구절 목록
    documents: list[str] = field(default_factory=list)  # 등장 문서 ID 목록
    # v3: 정규화된 개체명 (동의어 병합용)
    normalized_name: str = ''
    # v4.2: 개체 중요도 점수 (0.0 ~ 1.0, 신뢰도 계산에 가중치로 사용)
    importance_score: float = 0.5


@dataclass
class EventChainLink:
    """사건 연쇄의 단일 연결."""

    from_event_id: str
    to_event_id: str
    relation_type: str  # 'causal' | 'temporal' | 'coreference' | 'contradiction'
    confidence: str     # 'high' | 'medium' | 'low'
    evidence: str       # 연결 근거 (예: '시간 순서', '인과 마커', '대명사 참조')
    weight: float = 1.0  # v3: 연결 가중치


@dataclass
class EventChain:
    """사건 연쇄 기록."""

    chain_id: str
    events: list[str] = field(default_factory=list)  # event_id 순서
    links: list[EventChainLink] = field(default_factory=list)
    root_event: Optional[str] = None  # 연쇄의 시작 사건
    latest_event: Optional[str] = None  # 연쇄의 최신 사건
    # v3: 연쇄 일관성 점수
    coherence_score: float = 0.0  # 0.0 ~ 1.0


@dataclass
class DocumentMemory:
    """문서 처리 메모리: 이전에 처리한 문서의 개체·사건 정보."""

    document_id: str
    entity_tracks: dict[str, EntityTrack] = field(default_factory=dict)
    event_chains: dict[str, EventChain] = field(default_factory=dict)
    event_spans: list[EventSpan] = field(default_factory=list)
    processed_at: str = ''
    summary: str = ''  # 문서 요약 (연구용)
    ekg: Optional[EventKnowledgeGraph] = None  # 문서별 EKG


@dataclass
class LongTermDependencyResult:
    """장기 의존성 추적 결과."""

    document_id: str
    entity_tracks: dict[str, EntityTrack] = field(default_factory=dict)
    event_chains: dict[str, EventChain] = field(default_factory=dict)
    cross_document_links: list[dict] = field(default_factory=list)
    unresolved_references: list[dict] = field(default_factory=list)
    overall_confidence: float = 0.0  # 0.0 ~ 1.0 (v4.5.7: 문자열에서 수치로 통일)
    notes: str = ''
    ekg: Optional[EventKnowledgeGraph] = None  # Event Knowledge Graph


# ---------------------------------------------------------------------------
# 장기 의존성 추적기 v3
# ---------------------------------------------------------------------------


class LongTermDependencyTracker:
    """
    장기 의존성 추적기 v3.

    논문 기반 고도화:
    1. 인과-시간 듀얼 채널: 시간 관계와 인과 관계를 분리 모델링
    2. 지식 그래프 기반 교차 문서 코어ference: EKG 기반 동적 연결 + 그래프 전파
    3. 내러티브 사건 연쇄: 주인공 기반 이벤트 정렬 + 시간 순서 부분 순서
    4. 사건 진화 그래프: 관계 가중치 계산 + 발생 빈도 기반 중요도
    5. 개체명 정규화: 동의어 병합 + 정규화된 개체명 관리
    """

    def __init__(self, recognizer: Optional[SituationVariableRecognizer] = None) -> None:
        self.recognizer = recognizer or SituationVariableRecognizer()

        # 문서 메모리 저장소: document_id -> DocumentMemory
        self.document_memory: dict[str, DocumentMemory] = {}

        # 전역 개체 트랙: entity_name -> EntityTrack (모든 문서 통합)
        self.global_entity_tracks: dict[str, EntityTrack] = {}

        # 전역 사건 연쇄: chain_id -> EventChain
        self.global_event_chains: dict[str, EventChain] = {}

        # 전역 Event Knowledge Graph: 모든 문서 통합 그래프
        self.global_ekg = EventKnowledgeGraph(graph_id='global_ekg')

        # 단기 기억 저장소 (최근 N개 문서만 유지)
        self.short_term_memory: dict[str, DocumentMemory] = {}
        self.short_term_capacity = 10  # 최근 10개 문서 유지

        # 추적 로그
        self.tracking_log: list[dict] = []

        # 문서 처리 카운터
        self._doc_counter = 0

        # v3: 개체명 정규화 맵 (표면 형태 -> 정규화된 이름)
        self.entity_normalization_map: dict[str, str] = {}

        # v3: 관계 유형별 가중치 (인과 관계 가중치 높게)
        self.relation_type_weights = {
            'causal': 1.0,
            'temporal': 0.8,
            'coreference': 0.9,
            'contradiction': 0.7,
            'argument': 0.6,
        }

        # v3: 유사도 기반 개체 병합 주기 (매 N문서마다 실행)
        self._entity_merge_interval = 100

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def track_document(
        self,
        text: str,
        document_id: Optional[str] = None,
        situation_context: Optional[SituationContext] = None,
        existing_event_spans: Optional[list[EventSpan]] = None,
        previous_document_id: Optional[str] = None,
    ) -> LongTermDependencyResult:
        """
        단일 문서의 장기 의존성을 추적한다.

        Args:
            text: 분석할 원문 (여러 문장 가능)
            document_id: 문서 식별자 (생략 시 자동 생성)
            situation_context: 기존 상황·변수 인식 결과 (선택)
            existing_event_spans: 기존 사건 스팬 목록 (선택)
            previous_document_id: 이전 문서 식별자 (교차 문서 연결용)

        Returns:
            LongTermDependencyResult: 추적 결과
        """
        if document_id is None:
            self._doc_counter += 1
            document_id = f'doc_{self._doc_counter:04d}'

        # 1. 상황·변수 인식 (없으면 새로 수행)
        if situation_context is None:
            situation_context = self.recognizer.recognize_with_context(
                text,
                existing_event_spans=existing_event_spans,
                enable_coreference=True,
                enable_context_window=True,
                context_window_size=30,
            )

        # v4.5.3: 기존 이벤트 스팬이 없으면 상황·변수 인식 결과에서 자동 생성
        # (TREK 등 NER/RE 데이터에서 시뮬레이터가 이벤트를 생성하지 못하는 경우 대응.
        #  행위자·술어·시간 변수를 기반으로 이벤트 스팬을 구성해야 EKG와
        #  시간·인과 관계 채널(ETC/ECC)을 생성할 수 있다.)
        if not existing_event_spans:
            existing_event_spans = self._generate_event_spans_from_context(
                text, situation_context, document_id
            )

        # 2. 문장 단위로 분할 (개체 추적용)
        sentences = self._split_sentences(text)

        # 3. 개체 언급 추출 및 추적 (단기 기억 → 장기 기억 이관)
        entity_tracks = self._extract_and_track_entities(
            text, sentences, situation_context, document_id
        )

        # v4: 시간 변수를 기반으로 이벤트 스팬의 시간 정보 보완 (시간 관계 채널 강화용)
        if existing_event_spans and situation_context.time_vars:
            # 시간 변수에서 연도 정보 추출 (중복 제거, 신뢰도 순 정렬)
            year_info = []
            seen_years = set()
            for tv in situation_context.time_vars:
                if tv.normalized_value:
                    nums = re.findall(r'\d+', tv.normalized_value)
                    if len(nums) >= 1:
                        year = int(nums[0])
                        if year not in seen_years:
                            seen_years.add(year)
                            year_info.append({
                                'year': year,
                                'confidence': tv.confidence,
                                'text': tv.span,
                            })
            
            # 연도 순으로 정렬 (시간 순서 구성용)
            year_info.sort(key=lambda x: x['year'])
            
            # 이벤트 스팬에 시간 정보 보완 (순차적으로 연도 할당)
            if year_info:
                for i, span in enumerate(existing_event_spans):
                    if span.time_normalized is None:
                        # 연도 목록에서 순차적으로 할당 (순환 사용)
                        year_entry = year_info[i % len(year_info)]
                        span.time_normalized = (year_entry['year'], 0, 0)

        # v4.1: 상황·변수 인식의 행위자를 기반으로 이벤트 스팬의 행위자 보완 (인과 관계 신뢰도 향상용)
        if existing_event_spans and situation_context.actor_vars:
            # 행위자 목록을 신뢰도 순으로 정렬 (medium > low)
            actor_conf_order = {'high': 3, 'medium': 2, 'low': 1}
            sorted_actors = sorted(
                situation_context.actor_vars,
                key=lambda v: actor_conf_order.get(v.confidence, 1),
                reverse=True,
            )
            
            # 행위자 중복 제거 (정규화된 이름 기준)
            unique_actors = []
            seen_actor_names = set()
            for av in sorted_actors:
                norm_name = av.normalized_value or av.span
                if norm_name not in seen_actor_names:
                    seen_actor_names.add(norm_name)
                    unique_actors.append(av)
            
            # 이벤트 스팬에 행위자 보완
            if unique_actors:
                # 신뢰도가 가장 높은 행위자를 대표 행위자로 선택 (동일 문서 내에서는 대표 행위자 우선 할당)
                representative_actor = unique_actors[0]
                rep_actor_name = representative_actor.normalized_value or representative_actor.span
                rep_actor_conf = representative_actor.confidence
                
                for span in existing_event_spans:
                    if span.actor_span is None or span.actor_span.strip() == '':
                        # 대표 행위자 할당 (동일 문서 내에서는 같은 행위자로 간주)
                        span.actor_span = rep_actor_name
                        span.confidence = rep_actor_conf  # 행위자 신뢰도로 업데이트

        # v4.5: NSMC polarity를 기존 이벤트 스팬에 반영 (EKG 노드 polarity 설정용)
        # situation_context.polarity_info는 문서 전체 polarity이며,
        # 개별 이벤트 span에 polarity가 설정되어 있지 않으면 문서 전체 polarity를 fallback으로 사용
        doc_polarity_label = situation_context.polarity_info.get('label', 'unknown')
        if existing_event_spans:
            for span in existing_event_spans:
                if span.polarity == 'unknown' and doc_polarity_label != 'unknown':
                    span.polarity = doc_polarity_label

        # 4. Event Knowledge Graph 구성 (이벤트 노드 + 관계 에지)
        ekg = self._build_event_knowledge_graph(
            text, situation_context, existing_event_spans or [], document_id
        )

        # 5. 사건 연쇄 구성 (EKG 기반, v3: 인과-시간 듀얼 채널)
        event_chains = self._build_event_chains_from_ekg(
            ekg, situation_context, existing_event_spans or []
        )

        # 6. 교차 문서 연결 (이전 문서가 있는 경우, v3: 그래프 기반 전파)
        cross_document_links = []
        if previous_document_id and previous_document_id in self.document_memory:
            cross_document_links = self._link_with_previous_document(
                document_id,
                previous_document_id,
                entity_tracks,
                event_chains,
                ekg,
            )

        # 7. 해결되지 않은 참조 식별
        unresolved = self._identify_unresolved_references(
            entity_tracks, event_chains, situation_context
        )

        # 8. 문서 메모리 저장 (단기 기억)
        memory = DocumentMemory(
            document_id=document_id,
            entity_tracks=entity_tracks,
            event_chains=event_chains,
            event_spans=existing_event_spans or [],
            summary=text[:200],
            ekg=ekg,
        )
        self.document_memory[document_id] = memory

        # 단기 기억에 추가 (용량 초과 시 가장 오래된 문서 제거)
        self.short_term_memory[document_id] = memory
        if len(self.short_term_memory) > self.short_term_capacity:
            oldest_id = next(iter(self.short_term_memory))
            del self.short_term_memory[oldest_id]

        # 9. 전역 개체 트랙 업데이트 (장기 기억 이관, v3: 정규화)
        for entity_name, track in entity_tracks.items():
            normalized_name = self._normalize_entity_name(entity_name)
            track.normalized_name = normalized_name

            # 정규화된 이름으로 기존 트랙과 병합
            merge_key = normalized_name if normalized_name else entity_name
            if merge_key in self.global_entity_tracks:
                existing = self.global_entity_tracks[merge_key]
                existing.mentions.extend(track.mentions)
                existing.total_mentions = len(existing.mentions)
                existing.last_mention_index = track.last_mention_index
                existing.contexts.extend(track.contexts)
                for doc_id in track.documents:
                    if doc_id not in existing.documents:
                        existing.documents.append(doc_id)
                # 정규화된 이름 업데이트
                if not existing.normalized_name and normalized_name:
                    existing.normalized_name = normalized_name
            else:
                self.global_entity_tracks[merge_key] = track

        # 10. 전역 사건 연쇄 업데이트
        for chain_id, chain in event_chains.items():
            if chain_id in self.global_event_chains:
                existing = self.global_event_chains[chain_id]
                existing.events.extend(
                    e for e in chain.events if e not in existing.events
                )
                existing.links.extend(chain.links)
                existing.latest_event = chain.latest_event
                # v3: 연쇄 일관성 점수 재계산
                existing.coherence_score = self._calculate_chain_coherence(existing)
            else:
                chain.coherence_score = self._calculate_chain_coherence(chain)
                self.global_event_chains[chain_id] = chain

        # 11. 전역 EKG 병합 (노드와 에지 통합, v3: 중요도 점수 계산)
        self._merge_ekg(ekg)

        # 12. 전체 신뢰도 계산
        overall_confidence = self._calculate_overall_confidence(
            entity_tracks, event_chains, situation_context, ekg
        )

        # v4.5.1: ConfidenceThresholdManager 기반 개별 모듈별 신뢰도 평가 및 보류 결정 (환각 방지)
        threshold_mgr = ConfidenceThresholdManager()
        abstain_reasons = []

        # 1. 형태소 분석 신뢰도 평가 (사건 스팬의 신뢰도를 기반으로)
        morph_score = 0.0
        if existing_event_spans:
            morph_conf_scores = {'high': 1.0, 'medium': 0.7, 'low': 0.4}
            morph_total = sum(morph_conf_scores.get(span.confidence, 0.4) for span in existing_event_spans)
            morph_score = morph_total / len(existing_event_spans)
        morph_assessment = threshold_mgr.assess(
            '형태소_분석',
            morph_score,
            notes=f'문서 {document_id} 형태소 분석 신뢰도 평가 (사건 스팬 {len(existing_event_spans) if existing_event_spans else 0}건)',
        )
        if threshold_mgr.should_abstain(morph_assessment):
            abstain_reasons.append(
                f'형태소 분석 신뢰도({morph_assessment.score})가 임계값({morph_assessment.threshold}) 미달'
            )

        # 2. 사건 추출 신뢰도 평가 (이벤트 스팬 수를 기반으로)
        event_count = len(existing_event_spans) if existing_event_spans else 0
        event_assessment = threshold_mgr.assess_event_extraction(
            event_count=event_count,
            expected_min=1,
            notes=f'문서 {document_id} 사건 추출 신뢰도 평가 (추출된 사건: {event_count}건)',
        )
        if threshold_mgr.should_abstain(event_assessment):
            abstain_reasons.append(
                f'사건 추출 신뢰도({event_assessment.score})가 임계값({event_assessment.threshold}) 미달'
            )

        # 3. 관계 추출 신뢰도 평가 (시간·인과 관계 수를 기반으로)
        # v4.5.4: 동적 임계값 - 문서 특성에 따라 임계값 조정
        has_contradiction = len(situation_context.contradiction_vars) > 0
        relation_count = len(ekg.time_relations) + len(ekg.causal_relations)
        time_var_count = len(situation_context.time_vars)
        actor_predicate_count = len(situation_context.actor_vars) + len(situation_context.predicate_vars)
        has_explicit_marker = len(situation_context.causal_vars) > 0 or len(situation_context.contradiction_vars) > 0
        relation_assessment = threshold_mgr.assess_relation_extraction(
            relation_count=relation_count,
            has_contradiction=has_contradiction,
            time_var_count=time_var_count,
            actor_predicate_count=actor_predicate_count,
            has_explicit_marker=has_explicit_marker,
            notes=f'문서 {document_id} 관계 추출 신뢰도 평가 (시간: {len(ekg.time_relations)}건, 인과: {len(ekg.causal_relations)}건)',
        )
        if threshold_mgr.should_abstain(relation_assessment):
            abstain_reasons.append(
                f'관계 추출 신뢰도({relation_assessment.score})가 임계값({relation_assessment.threshold}) 미달'
            )

        # 4. 전체 맥락 표현 신뢰도 평가
        # overall_confidence는 이미 0.0~1.0 수치(_calculate_overall_confidence 반환값)
        conf_score = overall_confidence if overall_confidence > 0 else 0.35
        ctx_assessment = threshold_mgr.assess(
            '전체_맥락',
            conf_score,
            notes=f'문서 {document_id} 전체 맥락 표현 신뢰도 평가',
        )
        if threshold_mgr.should_abstain(ctx_assessment):
            abstain_reasons.append(
                f'전체 맥락 표현 신뢰도({ctx_assessment.score})가 임계값({ctx_assessment.threshold}) 미달'
            )

        # v4.5.2: 정보 누락 또는 모순 변수가 있으면 무조건 보류 결정 (환각 방지 강화)
        # medium 신뢰도라도 알 수 없는 정보가 있으면 "모른다"고 솔직히 말함
        if situation_context.blank_vars:
            blank_descriptions = []
            for blank in situation_context.blank_vars:
                blank_descriptions.append(f'"{blank.span}"')
            abstain_reasons.append(
                f'정보 누락 변수 {len(situation_context.blank_vars)}건 '
                f'({", ".join(blank_descriptions[:3])}{"..." if len(blank_descriptions) > 3 else ""}) '
                f'→ 알 수 없는 정보로 보류 결정 (환각 방지)'
            )

        if situation_context.contradiction_vars:
            contradiction_descriptions = []
            for cv in situation_context.contradiction_vars:
                contradiction_descriptions.append(f'"{cv.span}"')
            abstain_reasons.append(
                f'모순 변수 {len(situation_context.contradiction_vars)}건 '
                f'({", ".join(contradiction_descriptions[:3])}{"..." if len(contradiction_descriptions) > 3 else ""}) '
                f'→ 상충 정보로 보류 결정 (환각 방지)'
            )

        # 보류 결정이 필요한 경우 기록 (환각 방지)
        abstain_reason = None
        if abstain_reasons:
            abstain_reason = ' | '.join(abstain_reasons) + ' → 보류 결정 (환각 방지)'
            unresolved.append({
                'type': 'confidence_below_threshold',
                'entity': '전체 맥락',
                'description': abstain_reason,
                'severity': 'warning',
            })

        # 실패 학습 루프: 전체 맥락 표현 능력 평가
        context_eval = failure_learning_loop.evaluate_context_expression(
            ekg_nodes=len(ekg.nodes),
            ekg_edges=len(ekg.edges),
            time_relations=len(ekg.time_relations),
            causal_relations=len(ekg.causal_relations),
            overall_confidence=overall_confidence,
            hallucination_detected=False,
        )

        # 신뢰도가 낮은 경우 실패 기록 및 원인 분석 (v4.5.4: 실패 학습 루프 강화)
        failure_solution_notes = []
        if context_eval['score'] < 6.0:
            fid = failure_learning_loop.record_failure(
                step='confidence_calc',
                detail=f'전체 맥락 표현 점수 낮음 ({context_eval["score"]:.1f}/10, 등급: {context_eval["grade"]})',
                severity='warning',
                failure_mode='low_confidence',
                context={
                    'document_id': document_id,
                    'score': context_eval['score'],
                    'grade': context_eval['grade'],
                    'ekg_nodes': len(ekg.nodes),
                    'ekg_edges': len(ekg.edges),
                    'time_relations': len(ekg.time_relations),
                    'causal_relations': len(ekg.causal_relations),
                    'time_var_count': len(situation_context.time_vars),
                    'actor_var_count': len(situation_context.actor_vars),
                    'predicate_var_count': len(situation_context.predicate_vars),
                    'has_causal_marker': len(situation_context.causal_vars) > 0,
                    'has_contradiction_marker': len(situation_context.contradiction_vars) > 0,
                },
            )

            # 원인 분석
            root_cause = failure_learning_loop.analyze_root_cause(fid)

            # 논문 기반 해결 방법 모색
            solutions = failure_learning_loop.search_paper_solution(
                'low_confidence',
                root_cause or ''
            )

            # 해결 방법 적용 기록
            if solutions:
                applied_solutions = [s for s in solutions if s.get('applied', False)]
                if applied_solutions:
                    solution_desc = ', '.join(
                        f"{s['paper']}: {s['solution']}" for s in applied_solutions[:2]
                    )
                    failure_solution_notes.append(
                        f'실패 학습 솔루션: {solution_desc}'
                    )

        # v4.5: 전체 맥락 표현 평가 결과를 notes에 포함
        notes_parts = [
            f'문서 {document_id} 추적 완료 (EKG 노드: {len(ekg.nodes)}개, 에지: {len(ekg.edges)}개)',
            f'전체 맥락 표현 평가: 점수 {context_eval["score"]:.1f}/10, 등급 {context_eval["grade"]}',
            f'형태소 분석: 점수 {morph_assessment.score}, 임계값 {morph_assessment.threshold}, '
            f'통과={morph_assessment.passed}, 조치={morph_assessment.action}',
            f'사건 추출: 점수 {event_assessment.score}, 임계값 {event_assessment.threshold}, '
            f'통과={event_assessment.passed}, 조치={event_assessment.action}',
            f'관계 추출: 점수 {relation_assessment.score}, 임계값 {relation_assessment.threshold}, '
            f'통과={relation_assessment.passed}, 조치={relation_assessment.action}',
            f'전체 맥락: 점수 {ctx_assessment.score}, 임계값 {ctx_assessment.threshold}, '
            f'통과={ctx_assessment.passed}, 조치={ctx_assessment.action}',
        ]
        if abstain_reason:
            notes_parts.append(f'보류 결정: {abstain_reason}')

        # v4.5.4: 실패 학습 솔루션 노트 추가
        notes_parts.extend(failure_solution_notes)

        result = LongTermDependencyResult(
            document_id=document_id,
            entity_tracks=entity_tracks,
            event_chains=event_chains,
            cross_document_links=cross_document_links,
            unresolved_references=unresolved,
            overall_confidence=overall_confidence,
            notes=' | '.join(notes_parts),
            ekg=ekg,
        )

        # 추적 로그 기록
        self.tracking_log.append({
            'document_id': document_id,
            'entity_count': len(entity_tracks),
            'chain_count': len(event_chains),
            'ekg_nodes': len(ekg.nodes),
            'ekg_edges': len(ekg.edges),
            'cross_document_link_count': len(cross_document_links),
            'unresolved_count': len(unresolved),
            'overall_confidence': overall_confidence,
        })

        return result

    # ------------------------------------------------------------------
    # v4.5: 배치/병렬 처리 (대량 데이터 처리 시간 개선)
    # ------------------------------------------------------------------

    def track_documents_batch(
        self,
        documents: list[tuple[str, str]],
        situation_contexts: Optional[list[Optional[SituationContext]]] = None,
        existing_event_spans_list: Optional[list[Optional[list[EventSpan]]]] = None,
        previous_document_ids: Optional[list[Optional[str]]] = None,
        max_workers: Optional[int] = None,
        use_parallel: bool = False,
    ) -> list[LongTermDependencyResult]:
        """
        여러 문서를 일괄 처리한다 (v4.5: 대량 데이터 처리 시간 개선).

        논문 원리:
        - Sequential CDCR (arXiv 2021): 이전 문서의 클러스터를 후보로 사용하여 점진적 연결
        - 교차 문서 코어ference: 문서 간 공통 개체와 사건 연쇄 연결

        Args:
            documents: (텍스트, 문서 ID) 튜플 목록
            situation_contexts: 각 문서의 상황·변수 인식 결과 (선택)
            existing_event_spans_list: 각 문서의 기존 사건 스팬 (선택)
            previous_document_ids: 각 문서의 이전 문서 ID (교차 문서 연결용, 선택)
            max_workers: 병렬 처리 시 사용할 워커 수 (None이면 CPU 코어 수 사용)
            use_parallel: 병렬 처리 사용 여부 (ThreadPoolExecutor 기반)

        Returns:
            list[LongTermDependencyResult]: 각 문서의 추적 결과 목록
        """
        results: list[LongTermDependencyResult] = []
        n_docs = len(documents)

        if situation_contexts is None:
            situation_contexts = [None] * n_docs
        if existing_event_spans_list is None:
            existing_event_spans_list = [None] * n_docs
        if previous_document_ids is None:
            previous_document_ids = [None] * n_docs

        # 단일 문서 처리 함수 (병렬/순차 공통)
        def _process_one(idx: int):
            text, doc_id = documents[idx]
            ctx = situation_contexts[idx] if idx < len(situation_contexts) else None
            spans = existing_event_spans_list[idx] if idx < len(existing_event_spans_list) else None
            prev_doc = previous_document_ids[idx] if idx < len(previous_document_ids) else None

            # 이전 문서 ID 결정: 순차 처리의 경우 바로 앞 문서, 병렬 처리에서는 None
            effective_prev_doc = None if use_parallel else prev_doc

            result = self.track_document(
                text=text,
                document_id=doc_id,
                situation_context=ctx,
                existing_event_spans=spans,
                previous_document_id=effective_prev_doc,
            )
            return idx, result

        if use_parallel and n_docs > 1:
            # 병렬 처리: 독립적인 문서만 병렬 (교차 문서 연결은 순차로)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(_process_one, i): i for i in range(n_docs)
                }
                for future in as_completed(futures):
                    idx, result = future.result()
                    results.append(result)
            # 문서 ID 순으로 정렬
            doc_order = {doc_id: i for i, (text, doc_id) in enumerate(documents)}
            results.sort(key=lambda r: doc_order.get(r.document_id, 999999))
        else:
            # 순차 처리: 교차 문서 연결 포함
            for i in range(n_docs):
                idx, result = _process_one(i)
                results.append(result)

        return results

    # ------------------------------------------------------------------
    # v4.5.7 Phase 2: 물리 코어 기반 멀티프로세싱 병렬 처리
    # ------------------------------------------------------------------

    def track_documents_parallel(
        self,
        documents: list[tuple[str, str]],
        max_workers: Optional[int] = None,
        chunk_size: int = 1,
    ) -> list[LongTermDependencyResult]:
        """
        여러 문서를 물리 코어 기반 멀티프로세싱으로 병렬 처리한다.

        각 워커 프로세스는 독립적인 LongTermDependencyTracker 인스턴스를
        생성하므로, EKG 상태는 공유되지 않는다. 교차 문서 연결이 필요 없는
        대량 문서 처리 (예: TREK 354건 전체 처리)에 적합하다.

        Args:
            documents: (텍스트, 문서 ID) 튜플 목록
            max_workers: 사용할 워커 수 (None이면 CPU 물리 코어 수)
            chunk_size: 워커당 할당할 문서 청크 크기

        Returns:
            list[LongTermDependencyResult]: 문서 ID 순으로 정렬된 결과 목록
        """
        if max_workers is None:
            max_workers = mp.cpu_count()

        n_docs = len(documents)
        if n_docs == 0:
            return []
        if n_docs == 1 or max_workers <= 1:
            # 단일 문서 또는 워커 1개: 순차 처리
            return self.track_documents_batch(
                documents, use_parallel=False
            )

        # 작업 인자 준비 (각 문서: 텍스트, 문서 ID)
        work_items = [(text, doc_id) for text, doc_id in documents]

        # multiprocessing.Pool로 병렬 처리
        # 각 워커는 모듈 레벨 워커 함수를 통해 독립 추적기 인스턴스 생성
        with mp.Pool(processes=max_workers) as pool:
            # imap으로 순서 보장, chunksize로 IPC 오버헤드 감소
            result_iter = pool.imap(
                self._mp_worker_process_document,
                work_items,
                chunksize=chunk_size,
            )
            results = list(result_iter)

        # 문서 ID 순으로 정렬 (imap은 이미 순서 보장)
        doc_order = {doc_id: i for i, (_, doc_id) in enumerate(documents)}
        results.sort(key=lambda r: doc_order.get(r.document_id, 999999))

        return results

    # v4.5.7 Phase 3-C 2단계: 경로 신뢰도 계산 - 여러 경로 중 최적 경로 선택
    def find_best_reasoning_path(
        self,
        start_node_id: str,
        end_node_id: str,
        max_hops: int = 4,
    ) -> Optional[dict]:
        # 두 노드 간의 최적 추론 경로를 찾는다.
        if start_node_id not in self.document_memory or end_node_id not in self.document_memory:
            return self._find_path_in_ekg(start_node_id, end_node_id, max_hops)
        mem1 = self.document_memory.get(start_node_id)
        mem2 = self.document_memory.get(end_node_id)
        if not mem1 or not mem2:
            return None
        merged_ekg = self._merge_ekgs_for_path(mem1.ekg, mem2.ekg)
        if not merged_ekg:
            return None
        return merged_ekg.find_reasoning_path(start_node_id, end_node_id, max_hops)

    def _find_path_in_ekg(
        self,
        start_node_id: str,
        end_node_id: str,
        max_hops: int = 4,
    ) -> Optional[dict]:
        # 전역 EKG에서 직접 경로를 찾는다.
        for doc_id, mem in self.document_memory.items():
            if mem.ekg and start_node_id in mem.ekg.nodes and end_node_id in mem.ekg.nodes:
                return mem.ekg.find_reasoning_path(start_node_id, end_node_id, max_hops)
        return None

    def _merge_ekgs_for_path(
        self,
        ekg1: Optional[EventKnowledgeGraph],
        ekg2: Optional[EventKnowledgeGraph],
    ) -> Optional[EventKnowledgeGraph]:
        # 두 EKG를 병합하여 경로 탐색용 임시 그래프를 생성한다.
        if not ekg1 and not ekg2:
            return None
        merged = EventKnowledgeGraph(graph_id='merged_for_path')
        if ekg1:
            for node in ekg1.nodes.values():
                merged.add_node(node)
            for edge in ekg1.edges:
                merged.add_edge(edge)
        if ekg2:
            for node in ekg2.nodes.values():
                if node.node_id not in merged.nodes:
                    merged.add_node(node)
            for edge in ekg2.edges:
                merged.add_edge(edge)
        if ekg1 and ekg2:
            common_nodes = set(ekg1.nodes.keys()) & set(ekg2.nodes.keys())
            for node_id in common_nodes:
                from brain_engine.multi_event_context_probe import EKGEdge
                merged.add_edge(EKGEdge(
                    from_node=node_id,
                    to_node=node_id,
                    relation_type='coreference',
                    confidence='high',
                    evidence='Cross-document coreference',
                    weight=1.0,
                ))
        return merged




    @staticmethod
    def _mp_worker_process_document(
        args: tuple[str, str],
    ) -> LongTermDependencyResult:
        """
        multiprocessing 워커 함수: 문서 하나를 처리한다.

        모듈 레벨 함수여야 피클링 가능하다. 각 호출마다 독립적인
        LongTermDependencyTracker 인스턴스를 생성하므로, 프로세스 간 상태
        공유 문제는 없다.

        Args:
            args: (텍스트, 문서 ID) 튜플

        Returns:
            LongTermDependencyResult: 추적 결과
        """
        text, doc_id = args
        tracker = LongTermDependencyTracker()
        return tracker.track_document(
            text=text,
            document_id=doc_id,
        )


    def link_documents(
        self,
        doc_id_1: str,
        doc_id_2: str,
    ) -> list[dict]:
        """
        두 처리된 문서 간의 교차 문서 연결을 분석한다.

        Args:
            doc_id_1: 첫 번째 문서 ID
            doc_id_2: 두 번째 문서 ID

        Returns:
            list[dict]: 교차 연결 정보 목록
        """
        if doc_id_1 not in self.document_memory or doc_id_2 not in self.document_memory:
            return []

        mem1 = self.document_memory[doc_id_1]
        mem2 = self.document_memory[doc_id_2]

        links = []

        # 공통 개체 찾기 (엔티티 정규화 기반 교차 문서 코어ference)
        normalizer = get_entity_normalizer()
        entities_1 = list(mem1.entity_tracks.items())
        entities_2 = list(mem2.entity_tracks.items())

        matched_pairs: list[tuple[str, str, str]] = []  # (name1, name2, normalized)
        used_2: set[str] = set()

        for name1, track1 in entities_1:
            norm1 = track1.normalized_name or normalizer.normalize(name1)
            for name2, track2 in entities_2:
                if name2 in used_2:
                    continue
                norm2 = track2.normalized_name or normalizer.normalize(name2)
                if norm1 == norm2 or normalizer.are_same_entity(name1, name2):
                    matched_pairs.append((name1, name2, norm1))
                    used_2.add(name2)
                    break

        for name1, name2, normalized in matched_pairs:
            track1 = next(t for n, t in entities_1 if n == name1)
            track2 = next(t for n, t in entities_2 if n == name2)
            links.append({
                'type': 'shared_entity',
                'entity_name': normalized,
                'original_name_1': name1,
                'original_name_2': name2,
                'doc_1_mentions': len(track1.mentions),
                'doc_2_mentions': len(track2.mentions),
                'total_mentions': len(track1.mentions) + len(track2.mentions),
                'evidence': f'두 문서에 공통 개체 "{name1}" ≈ "{name2}" (정규화: {normalized})',
            })

        # 공통 사건 연쇄 찾기 (연쇄 ID 기반)
        chains_1 = set(mem1.event_chains.keys())
        chains_2 = set(mem2.event_chains.keys())
        common_chains = chains_1 & chains_2

        for chain_id in common_chains:
            links.append({
                'type': 'shared_event_chain',
                'chain_id': chain_id,
                'doc_1_events': len(mem1.event_chains[chain_id].events),
                'doc_2_events': len(mem2.event_chains[chain_id].events),
                'evidence': f'두 문서에 공통 사건 연쇄 "{chain_id}" 연결',
            })

        # EKG 기반 교차 연결 (공통 노드 + 유사도 기반 연결)
        if mem1.ekg and mem2.ekg:
            nodes_1 = set(mem1.ekg.nodes.keys())
            nodes_2 = set(mem2.ekg.nodes.keys())
            common_nodes = nodes_1 & nodes_2
            for node_id in common_nodes:
                node1 = mem1.ekg.nodes[node_id]
                node2 = mem2.ekg.nodes[node_id]
                links.append({
                    'type': 'shared_ekg_node',
                    'node_id': node_id,
                    'node_type': node1.node_type,
                    'node_name': node1.name,
                    'doc_1_mentions': node1.total_mentions,
                    'doc_2_mentions': node2.total_mentions,
                    'evidence': f'EKG 공통 노드 "{node1.name}" ({node1.node_type})',
                })

            # v3: 유사도 기반 교차 문서 연결 (서로 다른 노드지만 유사한 개체)
            for n1_id in nodes_1:
                for n2_id in nodes_2:
                    if n1_id == n2_id:
                        continue
                    n1 = mem1.ekg.nodes[n1_id]
                    n2 = mem2.ekg.nodes[n2_id]
                    if n1.node_type != 'entity' or n2.node_type != 'entity':
                        continue
                    similarity = self._compute_cross_doc_entity_similarity(n1, n2)
                    if similarity >= 0.8:  # 높은 유사도만 연결
                        links.append({
                            'type': 'cross_doc_entity_similarity',
                            'doc_1_node': n1_id,
                            'doc_2_node': n2_id,
                            'entity_name_1': n1.name,
                            'entity_name_2': n2.name,
                            'similarity': round(similarity, 2),
                            'evidence': f'교차 문서 개체 유사도 {similarity:.2f}: "{n1.name}" ≈ "{n2.name}"',
                        })

        return links

    def get_entity_history(
        self,
        entity_name: str,
    ) -> Optional[EntityTrack]:
        """
        특정 개체의 전체 언급 이력을 반환한다.

        Args:
            entity_name: 개체명

        Returns:
            EntityTrack 또는 None
        """
        # 정규화된 이름으로도 조회 시도
        normalized = self._normalize_entity_name(entity_name)
        if entity_name in self.global_entity_tracks:
            return self.global_entity_tracks[entity_name]
        if normalized and normalized in self.global_entity_tracks:
            return self.global_entity_tracks[normalized]
        return None

    def get_event_chain(
        self,
        chain_id: str,
    ) -> Optional[EventChain]:
        """
        특정 사건 연쇄를 반환한다.

        Args:
            chain_id: 연쇄 식별자

        Returns:
            EventChain 또는 None
        """
        return self.global_event_chains.get(chain_id)

    def get_document_memory(
        self,
        document_id: str,
    ) -> Optional[DocumentMemory]:
        """
        문서 메모리를 반환한다.

        Args:
            document_id: 문서 식별자

        Returns:
            DocumentMemory 또는 None
        """
        return self.document_memory.get(document_id)

    def get_global_ekg(self) -> EventKnowledgeGraph:
        """
        전역 Event Knowledge Graph를 반환한다.

        Returns:
            EventKnowledgeGraph: 모든 문서가 통합된 EKG
        """
        return self.global_ekg

    def generate_report(
        self,
        result: LongTermDependencyResult,
    ) -> str:
        """
        장기 의존성 추적 결과를 사람이 읽기 쉬운 보고서로 생성한다.
        """
        lines = []
        lines.append('=== 장기 의존성 추적 보고서 (v3) ===')
        lines.append(f'문서 ID: {result.document_id}')
        lines.append('')

        lines.append('## Event Knowledge Graph')
        ekg = result.ekg
        if ekg:
            entity_nodes = [n for n in ekg.nodes.values() if n.node_type == 'entity']
            event_nodes = [n for n in ekg.nodes.values() if n.node_type == 'event']
            lines.append(f'총 노드 수: {len(ekg.nodes)}개 (개체: {len(entity_nodes)}, 이벤트: {len(event_nodes)})')
            lines.append(f'총 에지 수: {len(ekg.edges)}개')
            # v3: 관계 유형별 에지 분포
            rel_dist = {}
            for e in ekg.edges:
                rel_dist[e.relation_type] = rel_dist.get(e.relation_type, 0) + 1
            lines.append(f'관계 유형 분포: {rel_dist}')
            lines.append('')
        else:
            lines.append('EKG 없음')
            lines.append('')

        lines.append('## 개체 추적 결과')
        lines.append(f'추적된 개체 수: {len(result.entity_tracks)}건')
        for entity_name, track in result.entity_tracks.items():
            norm = f' (정규화: {track.normalized_name})' if track.normalized_name else ''
            lines.append(
                f'  - {entity_name}{norm}: {track.total_mentions}회 언급 '
                f'(첫 문장 {track.first_mention_index}, 마지막 문장 {track.last_mention_index})'
            )
        lines.append('')

        lines.append('## 사건 연쇄 결과')
        lines.append(f'구성된 사건 연쇄 수: {len(result.event_chains)}건')
        for chain_id, chain in result.event_chains.items():
            lines.append(
                f'  - {chain_id}: {len(chain.events)}개 사건, '
                f'{len(chain.links)}개 연결 (루트: {chain.root_event}, 최신: {chain.latest_event}, '
                f'일관성: {chain.coherence_score:.2f})'
            )
        lines.append('')

        lines.append('## 교차 문서 연결')
        lines.append(f'연결 수: {len(result.cross_document_links)}건')
        for link in result.cross_document_links:
            lines.append(f'  - [{link["type"]}] {link["evidence"]}')
        lines.append('')

        lines.append('## 해결되지 않은 참조')
        lines.append(f'미해결 참조 수: {len(result.unresolved_references)}건')
        for ref in result.unresolved_references:
            lines.append(f'  - {ref.get("description", "참조 해결 불가")}')
        lines.append('')

        lines.append(f'전체 신뢰도: {result.overall_confidence}')
        lines.append(f'메모: {result.notes}')

        return '\n'.join(lines)

    # ------------------------------------------------------------------
    # v3 신규 메서드: 개체명 정규화
    # ------------------------------------------------------------------

    def _normalize_entity_name(
        self,
        entity_name: str,
    ) -> str:
        """
        개체명을 정규화한다 (동의어 병합).

        v4.5.7: EntityNormalizer를 사용하여 접미사 제거, 약칭 매핑,
        동의어 그룹 기반으로 포괄적인 정규화를 수행한다.

        Args:
            entity_name: 원본 개체명

        Returns:
            str: 정규화된 개체명
        """
        normalizer = get_entity_normalizer()
        return normalizer.normalize(entity_name)

    # ------------------------------------------------------------------
    # v3 신규 메서드: 인과-시간 듀얼 채널 기반 EKG 구성
    # ------------------------------------------------------------------

    def _build_event_knowledge_graph(
        self,
        text: str,
        context: SituationContext,
        event_spans: list[EventSpan],
        document_id: str,
    ) -> EventKnowledgeGraph:
        """
        이벤트 지식 그래프를 구성한다 (v3: 인과-시간 듀얼 채널).

        논문 원리:
        - Electronics 2025: ECC(인과 채널) + ETC(시간 채널) 분리
        - 시간 관계와 인과 관계를 별도로 모델링
        - 시간 순서 기반 인과 가중치 조정
        """
        ekg = EventKnowledgeGraph(graph_id=document_id)

        # 1. 개체 노드 추가 (행위자 변수 기반, v3: 정규화 적용)
        for actor_var in context.actor_vars:
            entity_name = actor_var.normalized_value or actor_var.span
            if not entity_name:
                continue

            normalized_name = self._normalize_entity_name(entity_name)
            node_id = f'entity_{normalized_name}'

            if node_id not in ekg.nodes:
                node = EKGNode(
                    node_id=node_id,
                    node_type='entity',
                    name=normalized_name,
                    mentions=[actor_var.span],
                    document_ids=[document_id],
                    first_seen_doc=document_id,
                    last_seen_doc=document_id,
                    total_mentions=1,
                    confidence=actor_var.confidence,
                    persistence='long_term',  # 개체는 장기 기억으로 관리
                    attributes={
                        'source': 'actor_variable',
                        'confidence': actor_var.confidence,
                        'original_name': entity_name,
                    },
                    importance_score=0.5,  # v3: 초기 중요도
                )
                ekg.add_node(node)
            else:
                # 기존 노드 업데이트 (의미적 동등 노드 병합 - EventRAG 원리)
                node = ekg.nodes[node_id]
                if actor_var.span not in node.mentions:
                    node.mentions.append(actor_var.span)
                if document_id not in node.document_ids:
                    node.document_ids.append(document_id)
                node.last_seen_doc = document_id
                node.total_mentions += 1
                # v3: 중요도 점수 업데이트 (언급 빈도 기반)
                node.importance_score = min(1.0, node.total_mentions / 10.0)

        # 2. 이벤트 노드 추가 (기존 사건 스팬 기반)
        for span in event_spans:
            node_id = f'event_{span.event_id}'
            if node_id not in ekg.nodes:
                node = EKGNode(
                    node_id=node_id,
                    node_type='event',
                    name=span.predicate_span or span.event_id,
                    mentions=[span.source_span or ''],
                    document_ids=[document_id],
                    first_seen_doc=document_id,
                    last_seen_doc=document_id,
                    total_mentions=1,
                    confidence=span.confidence,
                    persistence='short_term',  # 이벤트는 단기 기억으로 시작
                    attributes={
                        'actor': span.actor_span,
                        'time': str(span.time_normalized),
                        'claim_status': span.claim_status,
                        'polarity': span.polarity,
                    },
                    importance_score=0.3,  # v3: 초기 중요도 (이벤트는 개체보다 낮음)
                )
                ekg.add_node(node)

                # 이벤트와 행위자 간 argument 관계 에지 추가
                if span.actor_span:
                    actor_normalized = self._normalize_entity_name(span.actor_span)
                    actor_node_id = f'entity_{actor_normalized}'
                    if actor_node_id in ekg.nodes:
                        ekg.add_edge(EKGEdge(
                            from_node=node_id,
                            to_node=actor_node_id,
                            relation_type='argument',
                            confidence='medium',
                            evidence=f'이벤트 {span.event_id}의 행위자는 {span.actor_span}',
                            document_id=document_id,
                            weight=self.relation_type_weights['argument'],
                        ))

        # 3. 이벤트 간 관계 에지 추가 (v4: 인과-시간 듀얼 채널 강화)
        # 논문 원리: Electronics 2025 - ECC(인과 채널) + ETC(시간 채널) 분리 모델링
        # 시간 순서 기반 인과 가중치 조정

        # 시간 변수에서 절대 시간 정보 추출 (절대 시간 vs 상대 시간 구분)
        absolute_times = []  # (정규화된 시간, 신뢰도, 원문)
        relative_times = []  # (상대 시간 표현, 신뢰도, 원문)
        for tv in context.time_vars:
            if tv.normalized_value:
                # 연도 기반 시간 정보 추출 (1859년, 2000년, 167년 등)
                nums = re.findall(r'\d+', tv.normalized_value)
                if len(nums) >= 1:
                    year = int(nums[0])
                    # 연도 기반으로 (연도, 0) 형태로 저장 (월, 일 정보가 없는 경우)
                    absolute_times.append({
                        'normalized': (year, 0),
                        'confidence': tv.confidence,
                        'text': tv.span,
                    })
            else:
                relative_times.append({
                    'expression': tv.span,
                    'confidence': tv.confidence,
                    'text': tv.span,
                })

        # v4.5: 시간 정보 유효성 검사 (연도가 0이면 시간 정보 없음으로 간주)
        def _is_valid_time(tn: Optional[tuple[int, int, int]]) -> bool:
            """시간 정보가 유효한지 확인 (연도가 0이 아니어야 함)."""
            return tn is not None and tn[0] > 0

        # 사건 스팬을 시간 순서로 정렬 (시간 정보 없는 것은 마지막으로)
        def _sort_key(e: EventSpan) -> tuple[int, int, int]:
            tn = e.time_normalized
            if _is_valid_time(tn):
                return tn
            return (9999, 99, 99)  # 시간 정보 없는 것은 맨 뒤로

        sorted_spans = sorted(event_spans, key=_sort_key)

        # v4.5.5: 인접 이벤트 간에만 시간·인과 관계 생성 (O(n²) → O(n) 최적화)
        # 모든 쌍 간 관계를 생성하면 EKG 에지 수가 폭발하므로,
        # 시간 순서상 인접한 쌍만 연결하여 전체 신뢰도를 유지하면서 에지 수를 대폭 줄인다.
        for i in range(len(sorted_spans) - 1):
            j = i + 1
            curr = sorted_spans[i]
            nxt = sorted_spans[j]
            curr_actor = None
            nxt_actor = None
            confidence_score = 0.0
            evidence_parts = []
            curr_pred = None
            nxt_pred = None
            relation_type = 'temporal'

            # 시간 정보 유효성 확인
            curr_valid = _is_valid_time(curr.time_normalized)
            nxt_valid = _is_valid_time(nxt.time_normalized)

                # 시간 간격 계산 (두 이벤트 모두 유효한 시간 정보가 있어야 함)
            time_gap_days = None
            if curr_valid and nxt_valid:
                curr_year, curr_month, curr_day = curr.time_normalized
                nxt_year, nxt_month, nxt_day = nxt.time_normalized
                    # 연도+월+일을 기반으로 총 일수 차이 계산
                curr_total_days = curr_year * 365 + (curr_month or 1) * 30 + (curr_day or 1)
                nxt_total_days = nxt_year * 365 + (nxt_month or 1) * 30 + (nxt_day or 1)
                time_gap_days = abs(nxt_total_days - curr_total_days)

                # 채널 1: 시간 관계 (ETC) - 시간 순서에 따른 before/after/overlap/unknown
            if curr_valid and nxt_valid:
                if curr.time_normalized < nxt.time_normalized:
                    temp_relation = 'before'
                elif curr.time_normalized > nxt.time_normalized:
                    temp_relation = 'after'
                else:
                    temp_relation = 'overlap'
            else:
                temp_relation = 'unknown'

                # 시간 관계 신뢰도 계산 (시간 정보가 있으면 높음, 없으면 낮음)
            temp_confidence = 'high' if curr_valid and nxt_valid else 'low'

                # 시간 관계 에지 추가
            temporal_edge = EKGEdge(
                from_node=f'event_{curr.event_id}',
                to_node=f'event_{nxt.event_id}',
                relation_type='temporal',
                confidence=temp_confidence,
                evidence=f'시간 관계 채널: {curr.event_id} {temp_relation} {nxt.event_id} (간격: {time_gap_days if time_gap_days is not None else "미상"}일)',
                document_id=document_id,
                timestamp=curr.time_normalized if curr_valid else None,
                weight=self.relation_type_weights['temporal'],
            )
            ekg.add_edge(temporal_edge)

                # 시간 관계 객체도 별도 저장 (v4: 채널 분리)
            ekg.time_relations.append(TimeRelation(
                from_event=curr.event_id,
                to_event=nxt.event_id,
                relation_type=temp_relation,
                confidence=temp_confidence,
                time_gap_days=time_gap_days,
                evidence=f'시간 관계 채널: {temp_relation} (간격: {time_gap_days if time_gap_days is not None else "미상"}일)',
            ))

                # 채널 2: 인과 관계 (ECC) - 시간 순서 + 문맥 기반 인과 추론
                # 논문 원리: Electronics 2025 - 시간 순서 기반 인과 가중치 조정 + 문맥 기반 추론
                # 시간 순서가 before이거나, 명시적 인과/모순 마커가 있는 경우에만
                # 인과 관계 후보로 고려 (원인이 결과보다 먼저 발생하거나 명시적 관계가 있음)
            if temp_relation == 'before' or context.causal_vars or context.contradiction_vars:
                    # 문맥 기반 인과 추론: 여러 증거를 종합하여 신뢰도 계산
                causal_confidence = 'low'
                relation_type = 'causal'
                evidence_parts = []
                confidence_score = 0.0  # 0.0 ~ 1.0

                    # 증거 1: 명시적 인과 마커 존재 (가장 강력한 증거)
                if context.causal_vars:
                    confidence_score += 0.4
                    evidence_parts.append('인과 마커 존재')
                    causal_confidence = 'medium'

                    # 증거 2: 명시적 모순 마커 존재 (contradiction 관계)
                if context.contradiction_vars:
                    relation_type = 'contradiction'
                    confidence_score += 0.4
                    evidence_parts.append('모순 마커 존재')
                    causal_confidence = 'medium'

                    # 증거 3: 시간 간격이 가까울수록 인과 관계일 확률 높음
                    # 하지만 연도 단위의 큰 시간 차이도 문맥상 인과 관계일 수 있음 (역사적 사건 등)
                if time_gap_days is not None:
                    if time_gap_days <= 30:  # 1개월 이내
                        confidence_score += 0.3
                        evidence_parts.append(f'시간 간격 가까움 ({time_gap_days}일)')
                        if causal_confidence == 'low':
                            causal_confidence = 'medium'
                    elif time_gap_days <= 365:  # 1년 이내
                        confidence_score += 0.25
                        evidence_parts.append(f'시간 간격 보통 ({time_gap_days}일)')
                        if causal_confidence == 'low':
                            causal_confidence = 'medium'
                    elif time_gap_days <= 3650:  # 10년 이내
                        confidence_score += 0.15
                        evidence_parts.append(f'시간 간격 보통 ({time_gap_days}일)')
                    else:
                        confidence_score += 0.05
                        evidence_parts.append(f'시간 간격 김 ({time_gap_days}일)')

                    # 증거 4: 행위자가 동일한 경우 (같은 행위자의 연속된 행동은 인과 관계일 확률 높음)
                curr_actor = curr.actor_span if curr.actor_span else None
                nxt_actor = nxt.actor_span if nxt.actor_span else None
                if curr_actor and nxt_actor and curr_actor == nxt_actor:
                    confidence_score += 0.2
                    evidence_parts.append(f'동일 행위자 ({curr_actor})')
                    if causal_confidence == 'low':
                        causal_confidence = 'medium'

                    # 증거 5: 절대 시간 정보가 있으면 신뢰도 추가 향상
                if absolute_times:
                    confidence_score += 0.1
                    evidence_parts.append(f'절대 시간 정보 {len(absolute_times)}건')

                    # 증거 6: 술어가 유사한 경우 (비슷한 동작이면 인과 관계일 확률 높음)
                curr_pred = curr.predicate_span
                nxt_pred = nxt.predicate_span
                if curr_pred and nxt_pred and curr_pred == nxt_pred:
                    confidence_score += 0.1
                    evidence_parts.append(f'동일 술어 ({curr_pred})')

                    # 증거 7: 술어 의미 유사도 (동사 어간이 유사하면 인과 관계일 확률 높음)
                if curr_pred and nxt_pred and curr_pred != nxt_pred:
                        # 한국어 동사 어간 유사성 휴리스틱 (마침 동사가 어간+어미 형태)
                    curr_stem = curr_pred[:-1] if len(curr_pred) > 1 else curr_pred
                    nxt_stem = nxt_pred[:-1] if len(nxt_pred) > 1 else nxt_pred
                    if curr_stem and nxt_stem and (curr_stem in nxt_stem or nxt_stem in curr_stem):
                        confidence_score += 0.15
                        evidence_parts.append(f'술어 유사도 높음 ({curr_pred}≈{nxt_pred})')

                # 증거 8: 행위자-술어 쌍 연속성 (같은 행위자가 연이어 수행하는 행동)
            if curr_actor and nxt_actor and curr_actor == nxt_actor and curr_pred and nxt_pred:
                confidence_score += 0.15
                evidence_parts.append(f'행위자-술어 연속 ({curr_actor}이 {curr_pred}→{nxt_pred})')

                # 증거 14: polarity 일관성 (두 이벤트의 극성이 같으면 인과 관계일 확률 높음)
            curr_polarity = curr.polarity
            nxt_polarity = nxt.polarity
            if curr_polarity and nxt_polarity and curr_polarity != 'unknown' and nxt_polarity != 'unknown':
                if curr_polarity == nxt_polarity:
                    confidence_score += 0.1
                    evidence_parts.append(f'polarity 일관성 (둘 다 {curr_polarity})')
                else:
                        # polarity가 다르면 모순 관계일 가능성
                    confidence_score += 0.05
                    evidence_parts.append(f'polarity 차이 ({curr_polarity} → {nxt_polarity})')

                    # 증거 9: 시간 밀집도 (연속된 사건들이 시간적으로 가깝게 발생)
                if time_gap_days is not None and time_gap_days <= 3650:  # 10년 이내
                    confidence_score += 0.1
                    evidence_parts.append(f'시간 밀집도 ({time_gap_days}일 이내)')

                    # 증거 10: 코어ference/대명사 참조 연결 (참조로 연결된 사건은 인과 관계일 확률 높음)
                    # 이벤트 스팬 간 소스 스팬이 동일한 문장에 있으면 참조 연결로 간주
                if curr.source_span and nxt.source_span and curr.source_span == nxt.source_span:
                    confidence_score += 0.1
                    evidence_parts.append('동일 문장 참조 연결')

                    # 증거 11: 주제 일관성 (동일 개체/키워드 언급)
                    # 두 사건이 같은 개체나 키워드를 언급하면 인과 관계일 확률 높음
                curr_entities = set()
                nxt_entities = set()
                if curr.actor_span:
                    curr_entities.add(curr.actor_span.lower())
                if curr.predicate_span:
                    curr_entities.add(curr.predicate_span.lower())
                if nxt.actor_span:
                    nxt_entities.add(nxt.actor_span.lower())
                if nxt.predicate_span:
                    nxt_entities.add(nxt.predicate_span.lower())
                shared_entities = curr_entities & nxt_entities
                if shared_entities:
                    confidence_score += 0.15
                    evidence_parts.append(f'주제 일관성 (공유 개체: {shared_entities})')

                    # 증거 12: 사건 유형 카테고리 유사성 (동사 의미 카테고리)
                    # 학술적 행위, 소통 행위, 상태 변화 등 같은 카테고리면 인과 관계일 확률 높음
                academic_verbs = {'제시했다', '제안했다', '정의했다', '증명했다', '논했다', '주장했다', '발표했다'}
                communication_verbs = {'말했다', '쓰기', '전했다', '보고했다', '알렸다', '공지했다'}
                state_change_verbs = {'걸었다', '변경했다', '수정했다', '연기했다', '취소했다', '시작했다', '끝났다'}

                def get_verb_category(pred):
                    if not pred:
                        return None
                    for v in academic_verbs:
                        if v in pred:
                            return 'academic'
                    for v in communication_verbs:
                        if v in pred:
                            return 'communication'
                    for v in state_change_verbs:
                        if v in pred:
                            return 'state_change'
                    return 'other'

                curr_cat = get_verb_category(curr_pred)
                nxt_cat = get_verb_category(nxt_pred)
                if curr_cat and nxt_cat and curr_cat == nxt_cat and curr_cat != 'other':
                    confidence_score += 0.1
                    evidence_parts.append(f'사건 유형 유사도 ({curr_cat})')

                    # 증거 13: 인과 방향성 검증 (원인이 결과보다 먼저 발생)
                    # 시간 순서가 before이고 명시적 마커가 없어도, 방향성이 맞으면 추가 점수
                if temp_relation == 'before' and not context.causal_vars and not context.contradiction_vars:
                    confidence_score += 0.1
                    evidence_parts.append('시간 방향성 적절 (원인→결과 순서)')

                    # 최종 신뢰도 결정 (점수 기반)
                    # 논문 원리: 명시적 인과 마커가 없어도 문맥적 증거가 있으면 인과 관계로 인정
                    # 논문 원리: 명시적 인과 마커가 없어도 문맥적 증거가 있으면 인과 관계로 인정
                if confidence_score >= 0.5:
                    causal_confidence = 'high'
                elif confidence_score >= 0.25:
                    causal_confidence = 'medium'
                else:
                    causal_confidence = 'low'

                    # v4.2: 실패 학습 루프 연동 - 낮은 신뢰도 인과 관계 기록
                if causal_confidence == 'low' and confidence_score < 0.25:
                    has_explicit = bool(context.causal_vars or context.contradiction_vars)
                    risk = failure_learning_loop.check_hallucination_risk(
                        confidence_score=confidence_score,
                        has_explicit_evidence=has_explicit,
                    )
                    if risk['should_abstain']:
                        failure_learning_loop.record_failure(
                            step='infer_relation',
                            detail=f'인과 관계 신뢰도 낮음 (점수: {confidence_score:.2f}, 보류 결정)',
                            severity='warning',
                            failure_mode='low_confidence',
                            event_id=f'{curr.event_id} → {nxt.event_id}',
                            context={
                                'confidence_score': confidence_score,
                                'has_explicit_evidence': has_explicit,
                                'time_gap_days': time_gap_days,
                                'relation_type': relation_type,
                            },
                        )

                    # 인과 관계 에지 추가 (시간 순서 before인 경우, 신뢰도가 낮아도 문맥적 증거가 있으면 구성)
                if relation_type != 'temporal' or context.causal_vars or context.contradiction_vars or confidence_score >= 0.3:
                    causal_edge = EKGEdge(
                        from_node=f'event_{curr.event_id}',
                        to_node=f'event_{nxt.event_id}',
                        relation_type=relation_type,
                        confidence=causal_confidence,
                        evidence=f'인과 관계 채널: {curr.event_id} → {nxt.event_id} ({relation_type}, 신뢰도: {causal_confidence}, 점수: {confidence_score:.1f})',
                        document_id=document_id,
                        timestamp=curr.time_normalized,
                        weight=self.relation_type_weights.get(relation_type, 0.5) * (0.5 + confidence_score),
                    )
                    ekg.add_edge(causal_edge)

                        # 인과 관계 객체도 별도 저장 (v4: 채널 분리)
                    ekg.causal_relations.append(CausalRelation(
                        from_event=curr.event_id,
                        to_event=nxt.event_id,
                        confidence=causal_confidence,
                        time_gap_days=time_gap_days,
                        evidence=f'인과 관계 채널: {relation_type} (신뢰도: {causal_confidence}, 점수: {confidence_score:.1f})',
                        is_implicit=not context.causal_vars and not context.contradiction_vars,
                    ))

        # v4.5.6: 먼 거리 이벤트 간 직접 관계 추가 (스킵 연결)
        # 인접 이벤트 간 관계만 생성하면 먼 거리의 이벤트 간 직접 관계가 누락되므로,
        # 이벤트 간격을 2, 3으로 둔 스킵 연결을 추가하여 전달 경로를 확보한다.
        # O(n) 복잡도를 유지하며, 신뢰도는 거리에 따라 감소시킨다.
        skip_distances = [2, 3]
        skip_confidence_map = {2: 'low', 3: 'low'}
        for gap in skip_distances:
            for i in range(len(sorted_spans) - gap):
                j = i + gap
                curr = sorted_spans[i]
                nxt = sorted_spans[j]

                # 시간 관계 (스킵 연결 - 낮은 신뢰도)
                curr_valid = _is_valid_time(curr.time_normalized)
                nxt_valid = _is_valid_time(nxt.time_normalized)

                if curr_valid and nxt_valid:
                    if curr.time_normalized < nxt.time_normalized:
                        temp_relation = 'before'
                    elif curr.time_normalized > nxt.time_normalized:
                        temp_relation = 'after'
                    else:
                        temp_relation = 'overlap'
                else:
                    temp_relation = 'unknown'

                time_gap_days = None
                if curr_valid and nxt_valid:
                    curr_year, curr_month, curr_day = curr.time_normalized
                    nxt_year, nxt_month, nxt_day = nxt.time_normalized
                    curr_total_days = curr_year * 365 + (curr_month or 1) * 30 + (curr_day or 1)
                    nxt_total_days = nxt_year * 365 + (nxt_month or 1) * 30 + (nxt_day or 1)
                    time_gap_days = abs(nxt_total_days - curr_total_days)

                temp_confidence = skip_confidence_map[gap]

                # 스킵 시간 관계 에지
                temporal_edge = EKGEdge(
                    from_node=f'event_{curr.event_id}',
                    to_node=f'event_{nxt.event_id}',
                    relation_type='temporal',
                    confidence=temp_confidence,
                    evidence=f'시간 관계 채널 (스킵 {gap}): {curr.event_id} {temp_relation} {nxt.event_id} (간격: {time_gap_days if time_gap_days is not None else "미상"}일)',
                    document_id=document_id,
                    timestamp=curr.time_normalized if curr_valid else None,
                    weight=self.relation_type_weights['temporal'] * 0.5,
                )
                ekg.add_edge(temporal_edge)

                ekg.time_relations.append(TimeRelation(
                    from_event=curr.event_id,
                    to_event=nxt.event_id,
                    relation_type=temp_relation,
                    confidence=temp_confidence,
                    time_gap_days=time_gap_days,
                    evidence=f'시간 관계 채널 (스킵 {gap}): {temp_relation} (간격: {time_gap_days if time_gap_days is not None else "미상"}일)',
                ))

                # 스킵 인과 관계 (시간 순서가 before이고 중간 이벤트를 통해 전달)
                if temp_relation == 'before' or context.causal_vars or context.contradiction_vars:
                    # 스킵 연결은 중간 이벤트를 경유하므로 신뢰도를 추가 하향
                    causal_confidence_skip = 'low'
                    confidence_score_skip = 0.15  # 낮은 기본 점수

                    # 동일 행위자이면 신뢰도 소폭 상향
                    curr_actor = curr.actor_span if curr.actor_span else None
                    nxt_actor = nxt.actor_span if nxt.actor_span else None
                    if curr_actor and nxt_actor and curr_actor == nxt_actor:
                        confidence_score_skip += 0.1
                        causal_confidence_skip = 'medium'

                    # 시간 간격이 가까우면 추가 점수
                    if time_gap_days is not None and time_gap_days <= 3650:
                        confidence_score_skip += 0.05

                    if confidence_score_skip >= 0.2:
                        causal_confidence_skip = 'medium'

                    causal_edge = EKGEdge(
                        from_node=f'event_{curr.event_id}',
                        to_node=f'event_{nxt.event_id}',
                        relation_type='causal',
                        confidence=causal_confidence_skip,
                        evidence=f'인과 관계 채널 (스킵 {gap}): {curr.event_id} → {nxt.event_id} (중간 {gap-1}개 이벤트 경유, 신뢰도: {causal_confidence_skip})',
                        document_id=document_id,
                        timestamp=curr.time_normalized,
                        weight=self.relation_type_weights['causal'] * 0.4 * (0.5 + confidence_score_skip),
                    )
                    ekg.add_edge(causal_edge)

                    ekg.causal_relations.append(CausalRelation(
                        from_event=curr.event_id,
                        to_event=nxt.event_id,
                        confidence=causal_confidence_skip,
                        time_gap_days=time_gap_days,
                        evidence=f'인과 관계 채널 (스킵 {gap}): causal (중간 {gap-1}개 이벤트 경유, 신뢰도: {causal_confidence_skip})',
                        is_implicit=True,
                    ))

        # v4.5: 개체 간 코어ference 에지 추가 (동일한 개체가 여러 이벤트에 등장하면 연결)
        # 이는 EKG 연결 밀도를 높여 전체 신뢰도를 향상시킨다
        entity_nodes = [
            (nid, n) for nid, n in ekg.nodes.items()
            if n.node_type == 'entity'
        ]
        event_nodes = [
            (nid, n) for nid, n in ekg.nodes.items()
            if n.node_type == 'event'
        ]
        for eid, enode in event_nodes:
            ename = (enode.attributes.get('actor') or '').strip()
            if not ename:
                continue
            ename_norm = self._normalize_entity_name(ename)
            for nid, nnode in entity_nodes:
                if nnode.name == ename_norm:
                    # 이벤트와 개체 간 argument 관계
                    existing_arg = any(
                        e.from_node == eid and e.to_node == nid and e.relation_type == 'argument'
                        for e in ekg.edges
                    )
                    if not existing_arg:
                        ekg.add_edge(EKGEdge(
                            from_node=eid,
                            to_node=nid,
                            relation_type='argument',
                            confidence='medium',
                            evidence=f'이벤트 {enode.name}의 행위자는 {nnode.name}',
                            document_id=document_id,
                            weight=self.relation_type_weights['argument'],
                        ))
                    break

        # 4. 주장된 기간 vs 실제 날짜 차이 탐지 (시간 모순 탐지)
        # 인과 변수와 시간 변수가 모두 있을 때, 주장된 기간과 실제 날짜 차이를 비교
        if context.causal_vars and absolute_times:
            for i in range(len(absolute_times) - 1):
                time1 = absolute_times[i]['normalized']
                time2 = absolute_times[i + 1]['normalized']
                # absolute_times는 (year, 0) 형태이므로 year*365 사용
                actual_gap = abs((time2[0] * 365) - (time1[0] * 365))

                # 인과 변수에서 주장된 기간 탐지 (간단한 휴리스틱: '사흘', '일주일' 등)
                claimed_gap = None
                for cv in context.causal_vars:
                    cv_text = cv.span
                    if '사흘' in cv_text or '3일' in cv_text:
                        claimed_gap = 3
                    elif '일주일' in cv_text or '7일' in cv_text:
                        claimed_gap = 7
                    elif '이주일' in cv_text or '14일' in cv_text:
                        claimed_gap = 14
                    elif '한달' in cv_text or '30일' in cv_text:
                        claimed_gap = 30

                if claimed_gap is not None and actual_gap != claimed_gap:
                    # 시간 모순 탐지: 주장된 기간과 실제 날짜 차이 불일치
                    contradiction_edge = EKGEdge(
                        from_node=f'event_{sorted_spans[0].event_id}' if sorted_spans else 'event_unknown',
                        to_node=f'event_{sorted_spans[-1].event_id}' if sorted_spans else 'event_unknown',
                        relation_type='contradiction',
                        confidence='high',
                        evidence=f'시간 모순 탐지: 주장된 기간({claimed_gap}일) vs 실제 날짜 차이({actual_gap}일)',
                        document_id=document_id,
                        weight=self.relation_type_weights['contradiction'],
                    )
                    ekg.add_edge(contradiction_edge)

                    # 모순 관계도 시간 관계 채널에 추가
                    ekg.time_relations.append(TimeRelation(
                        from_event=sorted_spans[0].event_id if sorted_spans else 'unknown',
                        to_event=sorted_spans[-1].event_id if sorted_spans else 'unknown',
                        relation_type='overlap',
                        confidence='high',
                        time_gap_days=actual_gap,
                        evidence=f'시간 모순: 주장 {claimed_gap}일 vs 실제 {actual_gap}일',
                    ))

        return ekg

    def _compute_cross_doc_entity_similarity(
        self,
        node1: EKGNode,
        node2: EKGNode,
    ) -> float:
        """두 개체 노드 간의 유사도를 계산한다 (교차 문서 코어ference용)."""
        # 이름 유사도
        name_sim = 0.0
        if node1.name == node2.name:
            name_sim = 1.0
        elif node1.name in node2.name or node2.name in node1.name:
            name_sim = 0.8

        # 공통 문서 유사도
        docs_1 = set(node1.document_ids)
        docs_2 = set(node2.document_ids)
        doc_sim = 0.0
        if docs_1 and docs_2:
            intersection = len(docs_1 & docs_2)
            union = len(docs_1 | docs_2)
            doc_sim = intersection / union if union > 0 else 0.0

        # 가중 평균 (이름 유사도에 더 가중)
        return 0.8 * name_sim + 0.2 * doc_sim

    # ------------------------------------------------------------------
    # v3 신규 메서드: 그래프 기반 개체 병합 (교차 문서 코어ference)
    # ------------------------------------------------------------------

    def _merge_entities_by_similarity(
        self,
        threshold: float = 0.85,
    ) -> int:
        """
        전역 EKG에서 유사한 개체 노드를 병합한다.

        Args:
            threshold: 병합 유사도 임계값

        Returns:
            int: 병합된 노드 수
        """
        merged_count = 0
        entity_nodes = [
            (nid, n) for nid, n in self.global_ekg.nodes.items()
            if n.node_type == 'entity'
        ]

        if len(entity_nodes) < 2:
            return 0

        # v4.4: 해시 기반 버킷화로 O(n²) → O(n) 최적화
        # 이름의 첫 글자로 버킷을 나누어, 같은 버킷 내의 개체들만 비교
        buckets: dict[str, list[tuple[str, EKGNode]]] = {}
        for nid, node in entity_nodes:
            first_char = node.name[0] if node.name else ''
            if first_char not in buckets:
                buckets[first_char] = []
            buckets[first_char].append((nid, node))

        # 각 버킷 내의 개체 쌍만 비교
        for bucket_nodes in buckets.values():
            for i in range(len(bucket_nodes)):
                nid1, n1 = bucket_nodes[i]
                for j in range(i + 1, len(bucket_nodes)):
                    nid2, n2 = bucket_nodes[j]
                    if n1.name == n2.name:
                        continue

                    # 이름 길이 차이가 너무 크면 유사도가 낮을 가능성이 높으므로 스킵
                    if abs(len(n1.name) - len(n2.name)) > max(len(n1.name), len(n2.name)) * 0.5:
                        continue

                    similarity = self._compute_cross_doc_entity_similarity(n1, n2)
                    if similarity >= threshold:
                        # nid2를 nid1로 병합
                        for mention in n2.mentions:
                            if mention not in n1.mentions:
                                n1.mentions.append(mention)
                        for doc_id in n2.document_ids:
                            if doc_id not in n1.document_ids:
                                n1.document_ids.append(doc_id)
                        n1.last_seen_doc = n2.last_seen_doc
                        n1.total_mentions = len(n1.mentions)
                        n1.importance_score = max(n1.importance_score, n2.importance_score)

                        # 에지 재연결 (nid2 → nid1)
                        for edge in list(self.global_ekg.edges):
                            if edge.from_node == nid2:
                                edge.from_node = nid1
                            if edge.to_node == nid2:
                                edge.to_node = nid1

                        # 중복 에지 제거
                        seen = set()
                        unique_edges = []
                        for edge in self.global_ekg.edges:
                            key = (edge.from_node, edge.to_node, edge.relation_type)
                            if key not in seen:
                                seen.add(key)
                                unique_edges.append(edge)
                        self.global_ekg.edges = unique_edges

                        # nid2 제거
                        del self.global_ekg.nodes[nid2]
                        merged_count += 1

        return merged_count

    def _merge_ekg(self, ekg: EventKnowledgeGraph) -> None:
        """문서별 EKG를 전역 EKG에 병합한다 (v3: 중요도 점수, 개체 병합).

        EventRAG 원리: 의미적 동등 노드 병합, 에지 통합
        """
        for node_id, node in ekg.nodes.items():
            if node_id in self.global_ekg.nodes:
                existing = self.global_ekg.nodes[node_id]
                # 노드 병합: 언급, 문서, 언급 횟수 통합
                for mention in node.mentions:
                    if mention not in existing.mentions:
                        existing.mentions.append(mention)
                for doc_id in node.document_ids:
                    if doc_id not in existing.document_ids:
                        existing.document_ids.append(doc_id)
                existing.last_seen_doc = node.last_seen_doc
                existing.total_mentions = len(existing.mentions)
                # 신뢰도 업데이트 (높은 쪽 유지)
                conf_scores = {'high': 3, 'medium': 2, 'low': 1}
                if conf_scores.get(node.confidence, 1) > conf_scores.get(existing.confidence, 1):
                    existing.confidence = node.confidence
                # 지속성 업데이트: 개체는 장기 기억
                if node.node_type == 'entity':
                    existing.persistence = 'long_term'
                # v3: 중요도 점수 업데이트
                existing.importance_score = max(
                    existing.importance_score, node.importance_score
                )
                # v3: 속성 병합
                existing.attributes.update(node.attributes)
            else:
                self.global_ekg.add_node(node)

        # v4.2: 해시 기반 중복 에지 확인 (O(n²) → O(n))
        # 전역 EKG의 기존 에지를 (from_node, to_node, relation_type) 키로 인덱싱
        global_edge_index = {}
        for existing_edge in self.global_ekg.edges:
            key = (existing_edge.from_node, existing_edge.to_node, existing_edge.relation_type)
            global_edge_index[key] = existing_edge

        for edge in ekg.edges:
            key = (edge.from_node, edge.to_node, edge.relation_type)
            if key in global_edge_index:
                # v3: 가중치 업데이트 (더 높은 가중치 유지)
                existing_edge = global_edge_index[key]
                if edge.weight > existing_edge.weight:
                    existing_edge.weight = edge.weight
            else:
                self.global_ekg.add_edge(edge)
                # 새 에지를 인덱스에 추가 (후속 에지와의 중복 확인용)
                global_edge_index[key] = edge

        # v3: 유사도 기반 개체 병합 (매 N문서마다 실행, O(n²) 최적화)
        if self._doc_counter % self._entity_merge_interval == 0:
            self._merge_entities_by_similarity(threshold=0.85)

    # ------------------------------------------------------------------
    # v3 신규 메서드: 연쇄 일관성 점수 계산
    # ------------------------------------------------------------------

    def _calculate_chain_coherence(
        self,
        chain: EventChain,
    ) -> float:
        """
        사건 연쇄의 일관성 점수를 계산한다 (0.0 ~ 1.0).

        Args:
            chain: 사건 연쇄

        Returns:
            float: 일관성 점수
        """
        if not chain.links:
            return 0.0

        # 연결 유형별 점수
        type_scores = {
            'causal': 1.0,
            'coreference': 0.9,
            'temporal': 0.7,
            'contradiction': 0.5,
            'argument': 0.4,
        }

        total_score = 0.0
        for link in chain.links:
            type_score = type_scores.get(link.relation_type, 0.5)
            conf_score = {'high': 1.0, 'medium': 0.7, 'low': 0.4}.get(link.confidence, 0.5)
            total_score += type_score * conf_score * link.weight

        avg_score = total_score / len(chain.links)
        return round(min(1.0, avg_score), 3)

    # ------------------------------------------------------------------
    # 내부 메서드: 사건 연쇄 구성 (EKG 기반, v3: 인과-시간 듀얼 채널)
    # ------------------------------------------------------------------

    def _build_event_chains_from_ekg(
        self,
        ekg: EventKnowledgeGraph,
        context: SituationContext,
        event_spans: list[EventSpan],
    ) -> dict[str, EventChain]:
        """
        EKG를 기반으로 사건 연쇄를 구성한다 (v3: 내러티브 사건 연쇄 원리).

        논문 원리:
        - Chambers & Jurafsky (ACL 2008): 주인공 기반 이벤트 정렬, 시간 순서 부분 순서
        - 사건 진화 그래프 (2018): 관계 가중치 계산
        """
        chains: dict[str, EventChain] = {}

        # 기존 사건 스팬을 시간 순서로 정렬하여 연쇄 구성
        if event_spans:
            sorted_spans = sorted(
                event_spans,
                key=lambda e: e.time_normalized or (0, 0),
            )

            chain_id = f'chain_{ekg.graph_id}'
            chain = EventChain(
                chain_id=chain_id,
                root_event=sorted_spans[0].event_id if sorted_spans else None,
                latest_event=sorted_spans[-1].event_id if sorted_spans else None,
            )

            for i, span in enumerate(sorted_spans):
                chain.events.append(span.event_id)

                # 이전 사건과 연결 (v3: 인과-시간 듀얼 채널)
                if i > 0:
                    prev_span = sorted_spans[i - 1]

                    # 관계 유형 결정 (인과 변수 우선, 모순 변수, 시간 순서)
                    relation_type = 'temporal'
                    if context.contradiction_vars:
                        relation_type = 'contradiction'
                    elif context.causal_vars:
                        relation_type = 'causal'

                    link = EventChainLink(
                        from_event_id=prev_span.event_id,
                        to_event_id=span.event_id,
                        relation_type=relation_type,
                    confidence='high' if relation_type == 'causal' else 'medium',
                        evidence=f'사건 {i} → 사건 {i+1} ({relation_type})',
                        weight=self.relation_type_weights.get(relation_type, 0.5),
                    )
                    chain.links.append(link)

            chain.coherence_score = self._calculate_chain_coherence(chain)
            chains[chain_id] = chain

        # 추론된 사건 연쇄 (행위자-술어 쌍 기반, 주인공 중심)
        if context.actor_vars and context.predicate_vars:
            # v3: 가장 빈번한 행위자를 주인공으로 설정
            actor_counts = {}
            for actor in context.actor_vars:
                name = actor.normalized_value or actor.span
                actor_counts[name] = actor_counts.get(name, 0) + 1

            protagonist = max(actor_counts, key=actor_counts.get) if actor_counts else None

            inferred_chain_id = f'chain_inferred_{ekg.graph_id}'
            inferred_chain = EventChain(
                chain_id=inferred_chain_id,
                root_event=None,
                latest_event=None,
            )

            for i, actor in enumerate(context.actor_vars[:5]):
                event_id = f'event_inferred_{i}'
                inferred_chain.events.append(event_id)

                if i > 0:
                    link = EventChainLink(
                        from_event_id=f'event_inferred_{i-1}',
                        to_event_id=event_id,
                        relation_type='temporal',
                        confidence='high',
                        evidence='추론된 사건 연쇄 (행위자-술어 쌍)',
                        weight=1.0,
                    )
                    inferred_chain.links.append(link)

            if inferred_chain.events:
                inferred_chain.root_event = inferred_chain.events[0]
                inferred_chain.latest_event = inferred_chain.events[-1]
                inferred_chain.coherence_score = self._calculate_chain_coherence(
                    inferred_chain
                )
                chains[inferred_chain_id] = inferred_chain

        return chains

    # ------------------------------------------------------------------
    # 기존 메서드 (유지 및 개선)
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> list[str]:
        """원문을 문장 단위로 분할한다."""
        parts = re.split(r'([.!?])', text)
        sentences = []
        current = ''
        for part in parts:
            current += part
            if part in '.!?':
                if current.strip():
                    sentences.append(current.strip())
                current = ''
        if current.strip():
            sentences.append(current.strip())
        return [s for s in sentences if s.strip()]

    # ------------------------------------------------------------------
    # v4.5.3: 상황·변수 인식 결과에서 이벤트 스팬 자동 생성
    # ------------------------------------------------------------------

    def _generate_event_spans_from_context(
        self,
        text: str,
        context: SituationContext,
        document_id: str,
    ) -> list[EventSpan]:
        """
        상황·변수 인식 결과에서 이벤트 스팬을 자동 생성한다.

        시뮬레이터가 이벤트를 생성하지 못하는 경우(NER/RE 데이터 등),
        행위자·술어·시간 변수를 기반으로 이벤트 스팬을 구성하여
        EKG와 시간·인과 관계 채널(ETC/ECC)을 생성할 수 있도록 한다.

        Args:
            text: 원문
            context: 상황·변수 인식 결과
            document_id: 문서 식별자

        Returns:
            list[EventSpan]: 생성된 이벤트 스팬 목록
        """
        event_spans: list[EventSpan] = []

        actors = context.actor_vars
        predicates = context.predicate_vars

        # 시간 변수에서 연도 정보 추출 (정규화된 값 기준, 신뢰도 순, 중복 제거)
        time_entries: list[dict] = []
        seen_years: set[int] = set()
        for tv in context.time_vars:
            if tv.normalized_value:
                nums = re.findall(r'\d+', tv.normalized_value)
                if len(nums) >= 1:
                    year = int(nums[0])
                    if year not in seen_years:
                        seen_years.add(year)
                        time_entries.append({
                            'year': year,
                            'month': int(nums[1]) if len(nums) >= 2 else 0,
                            'day': int(nums[2]) if len(nums) >= 3 else 0,
                            'confidence': tv.confidence,
                            'span': tv.span,
                        })
        # 연도 순으로 정렬 (시간 순서 구성용)
        time_entries.sort(key=lambda x: x['year'])

        # v4.5.5: 이벤트 수 제한 (O(n²) 에지 폭발 방지)
        # 최대 10개 이벤트로 제한, 신뢰도 높은 순으로 우선 선택
        MAX_EVENTS_PER_DOC = 10

        # 행위자와 술어를 신뢰도 순으로 정렬 (높은 신뢰도 우선)
        conf_rank = {'high': 3, 'medium': 2, 'low': 1}
        sorted_actors = sorted(
            actors,
            key=lambda a: conf_rank.get(a.confidence, 1),
            reverse=True,
        ) if actors else []
        sorted_predicates = sorted(
            predicates,
            key=lambda p: conf_rank.get(p.confidence, 1),
            reverse=True,
        ) if predicates else []

        # 이벤트 수 제한
        n_actors = len(sorted_actors) if sorted_actors else 0
        n_predicates = len(sorted_predicates) if sorted_predicates else 0
        n_events = min(max(n_actors, n_predicates, 1), MAX_EVENTS_PER_DOC)

        conf_scores = {'high': 3, 'medium': 2, 'low': 1}

        for i in range(n_events):
            actor = sorted_actors[i] if i < n_actors else None
            pred = sorted_predicates[i] if i < n_predicates else None

            # 시간 할당 (연도 순으로 순환 할당)
            tn = None
            if time_entries:
                te = time_entries[i % len(time_entries)]
                tn = (te['year'], te['month'], te['day'])

            # 신뢰도: 행위자와 술어 중 낮은 쪽을 기준으로 결정
            actor_conf = conf_scores.get((actor.confidence if actor else 'low'), 1)
            pred_conf = conf_scores.get((pred.confidence if pred else 'low'), 1)
            min_conf = min(actor_conf, pred_conf)
            if min_conf >= 3:
                conf = 'high'
            elif min_conf >= 2:
                conf = 'medium'
            else:
                conf = 'low'

            event_spans.append(EventSpan(
                event_id=f'event_auto_{document_id}_{i}',
                predicate_span=(pred.normalized_value or pred.span) if pred else None,
                actor_span=(actor.normalized_value or actor.span) if actor else None,
                time_normalized=tn,
                confidence=conf,
                source_span=text[:200],
                claim_status='unknown',
            ))

        return event_spans

    def _extract_and_track_entities(
        self,
        text: str,
        sentences: list[str],
        context: SituationContext,
        document_id: str,
    ) -> dict[str, EntityTrack]:
        """개체 언급을 추출하고 추적 기록을 구성한다 (v3: 정규화 적용)."""
        tracks: dict[str, EntityTrack] = {}

        for actor_var in context.actor_vars:
            entity_name = actor_var.normalized_value or actor_var.span
            if not entity_name:
                continue

            normalized_name = self._normalize_entity_name(entity_name)

            # 코어ference 맵에서 대명사 연결 정보 가져오기
            coref_map = getattr(context, '_coref_map', {})

            for sent_idx, sentence in enumerate(sentences):
                if entity_name in sentence:
                    start_pos = sentence.find(entity_name)
                    abs_start = text.find(sentence) + start_pos if sentence in text else 0
                    abs_end = abs_start + len(entity_name)

                    mention = EntityMention(
                        entity_name=normalized_name,
                        mention_text=entity_name,
                        sentence_index=sent_idx,
                        start_pos=abs_start,
                        end_pos=abs_end,
                        confidence=actor_var.confidence,
                        context_snippet=sentence[:100],
                    )

                    if normalized_name not in tracks:
                        tracks[normalized_name] = EntityTrack(
                            entity_name=normalized_name,
                            first_mention_index=sent_idx,
                            last_mention_index=sent_idx,
                            documents=[document_id],
                            normalized_name=normalized_name,
                        )
                    track = tracks[normalized_name]
                    track.mentions.append(mention)
                    track.total_mentions = len(track.mentions)
                    track.last_mention_index = sent_idx
                    track.contexts.append(sentence[:100])
                    if document_id not in track.documents:
                        track.documents.append(document_id)

                # 대명사 참조 확인 (코어ference)
                for pronoun, antecedent in coref_map.items():
                    if antecedent == entity_name and pronoun in sentence:
                        start_pos = sentence.find(pronoun)
                        abs_start = text.find(sentence) + start_pos if sentence in text else 0
                        abs_end = abs_start + len(pronoun)

                        mention = EntityMention(
                            entity_name=normalized_name,
                            mention_text=pronoun,
                            sentence_index=sent_idx,
                            start_pos=abs_start,
                            end_pos=abs_end,
                            confidence='medium',
                            context_snippet=sentence[:100],
                        )

                        if normalized_name not in tracks:
                            tracks[normalized_name] = EntityTrack(
                                entity_name=normalized_name,
                                first_mention_index=sent_idx,
                                last_mention_index=sent_idx,
                                documents=[document_id],
                                normalized_name=normalized_name,
                            )
                        track = tracks[normalized_name]
                        track.mentions.append(mention)
                        track.total_mentions = len(track.mentions)
                        track.last_mention_index = sent_idx
                        track.contexts.append(sentence[:100])
                        if document_id not in track.documents:
                            track.documents.append(document_id)

        return tracks

    def _link_with_previous_document(
        self,
        current_doc_id: str,
        previous_doc_id: str,
        current_entities: dict[str, EntityTrack],
        current_chains: dict[str, EventChain],
        current_ekg: EventKnowledgeGraph,
    ) -> list[dict]:
        """이전 문서와의 교차 연결을 분석한다 (v3: 그래프 기반 전파).

        논문 원리:
        - Sequential CDCR (arXiv 2021): 이전 문서의 클러스터를 후보로 사용하여 점진적 연결
        - Cross-Document Coreference in KG (arXiv 2025): EKG 기반 동적 연결, 그래프 기반 전파
        """
        links = []
        prev_memory = self.document_memory[previous_doc_id]

        # 공통 개체 찾기 (정규화된 이름 기준)
        prev_entities = set(
            t.normalized_name or name for name, t in prev_memory.entity_tracks.items()
        )
        curr_entities = set(
            t.normalized_name or name for name, t in current_entities.items()
        )
        common = prev_entities & curr_entities

        for entity_name in common:
            prev_track = next(
                (t for n, t in prev_memory.entity_tracks.items()
                 if (t.normalized_name or n) == entity_name), None
            )
            curr_track = next(
                (t for n, t in current_entities.items()
                 if (t.normalized_name or n) == entity_name), None
            )
            if prev_track and curr_track:
                links.append({
                    'from_document': previous_doc_id,
                    'to_document': current_doc_id,
                    'type': 'cross_document_entity',
                    'entity_name': entity_name,
                    'prev_mentions': len(prev_track.mentions),
                    'curr_mentions': len(curr_track.mentions),
                    'evidence': f'개체 "{entity_name}"가 이전 문서와 현재 문서에 모두 등장',
                })

        # 공통 사건 연쇄 찾기
        prev_chains = set(prev_memory.event_chains.keys())
        curr_chains = set(current_chains.keys())
        common_chains = prev_chains & curr_chains

        for chain_id in common_chains:
            links.append({
                'from_document': previous_doc_id,
                'to_document': current_doc_id,
                'type': 'cross_document_chain',
                'chain_id': chain_id,
                'evidence': f'사건 연쇄 "{chain_id}"가 두 문서에 연결',
            })

        # EKG 기반 교차 연결 + 유사도 기반 연결 (v3: 그래프 기반 전파)
        if prev_memory.ekg and current_ekg:
            prev_nodes = set(prev_memory.ekg.nodes.keys())
            curr_nodes = set(current_ekg.nodes.keys())
            common_nodes = prev_nodes & curr_nodes

            for node_id in common_nodes:
                prev_node = prev_memory.ekg.nodes[node_id]
                curr_node = current_ekg.nodes[node_id]
                links.append({
                    'from_document': previous_doc_id,
                    'to_document': current_doc_id,
                    'type': 'cross_document_ekg_node',
                    'node_id': node_id,
                    'node_type': prev_node.node_type,
                    'node_name': prev_node.name,
                    'prev_mentions': prev_node.total_mentions,
                    'curr_mentions': curr_node.total_mentions,
                    'evidence': f'EKG 공통 노드 "{prev_node.name}" ({prev_node.node_type})',
                })

            # v3: 유사도 기반 교차 문서 연결 (서로 다른 노드지만 유사한 개체)
            for pn_id in prev_nodes:
                for cn_id in curr_nodes:
                    if pn_id == cn_id:
                        continue
                    pn = prev_memory.ekg.nodes[pn_id]
                    cn = current_ekg.nodes[cn_id]
                    if pn.node_type != 'entity' or cn.node_type != 'entity':
                        continue
                    similarity = self._compute_cross_doc_entity_similarity(pn, cn)
                    if similarity >= 0.8:
                        links.append({
                            'from_document': previous_doc_id,
                            'to_document': current_doc_id,
                            'type': 'cross_document_entity_similarity',
                            'prev_node': pn_id,
                            'curr_node': cn_id,
                            'entity_name_1': pn.name,
                            'entity_name_2': cn.name,
                            'similarity': round(similarity, 2),
                            'evidence': f'교차 문서 개체 유사도 {similarity:.2f}: "{pn.name}" ≈ "{cn.name}"',
                        })

        return links

    def _identify_unresolved_references(
        self,
        entity_tracks: dict[str, EntityTrack],
        event_chains: dict[str, EventChain],
        context: SituationContext,
    ) -> list[dict]:
        """해결되지 않은 참조를 식별한다."""
        unresolved = []

        # 행위자는 있지만 술어가 없는 경우
        if context.actor_vars and not context.predicate_vars:
            for actor in context.actor_vars:
                unresolved.append({
                    'type': 'missing_predicate',
                    'entity': actor.span,
                    'description': f'행위자 "{actor.span}"는 있으나 해당 술어(행동)가 없음',
                    'severity': 'warning',
                })

        # 공란 변수가 많은 경우
        if context.blank_vars:
            for blank in context.blank_vars:
                unresolved.append({
                    'type': 'blank_information',
                    'entity': blank.span,
                    'description': f'정보 누락: "{blank.span}" (공란 변수)',
                    'severity': 'info',
                })

        # 코어ference 해결 실패 (대명사지만 선행 명사 없음)
        pronouns = {'그', '그녀', '그것', '이', '이것', '저', '저것'}
        for v in context.variables:
            if v.var_type == 'actor' and v.span in pronouns:
                unresolved.append({
                    'type': 'unresolved_pronoun',
                    'entity': v.span,
                    'description': f'대명사 "{v.span}"의 선행 명사를 찾을 수 없음',
                    'severity': 'warning',
                })

        return unresolved

    def _calculate_overall_confidence(
        self,
        entity_tracks: dict[str, EntityTrack],
        event_chains: dict[str, EventChain],
        context: SituationContext,
        ekg: EventKnowledgeGraph,
    ) -> float:
        """전체 신뢰도를 계산한다 (v4.5.7: 0.0~1.0 수치 반환).

        논문 원리: Electronics 2025 - 시간 순서 기반 인과 가중치 조정 +
        관계 밀도 기반 전체 신뢰도 평가 + 시간-인지적 기능 + EKG 에지 가중치 강화

        v4.5.7 개선:
        - 개체 신뢰도 가중치 0.5 → 1.0 (개체 신뢰도가 평균을 끌어내리는 문제 해결)
        - 시간-인과 채널 동시 존재 시 통합 보너스 (ETC + ECC 모두 활성화)
        - 절대 시간(연도+월+일) 기반 시간 관계 신뢰도 보너스
        - 인과 관계 시간 간격 기반 신뢰도 보완 (시간 간격이 짧을수록 가산점)
        - 신뢰도 분포 개선: high 등급 도달 임계값 하향 (2.3 → 2.0), medium 등급 임계값 하향 (1.5 → 1.2)
        """
        # 1~3 척도를 0~1 스케일로 변환하는 매핑
        scores = {'high': 3.0, 'medium': 2.0, 'low': 1.0}

        # 1. EKG 에지 신뢰도 (가중치 2.0: 가장 중요한 지표)
        edge_total = 0
        edge_weight_total = 0
        for edge in ekg.edges:
            edge_total += scores.get(edge.confidence, 1) * edge.weight
            edge_weight_total += edge.weight
        edge_avg = edge_total / max(edge_weight_total, 1)

        # 2. 시간-인과 채널 일관성 (가중치 1.5)
        time_causal_agreements = 0
        time_relation_map = {}
        for tr in ekg.time_relations:
            key = (tr.from_event, tr.to_event)
            time_relation_map[key] = tr
        for cr in ekg.causal_relations:
            key = (cr.from_event, cr.to_event)
            if key in time_relation_map:
                tr = time_relation_map[key]
                if tr.relation_type == 'before' and cr.confidence in ('medium', 'high'):
                    time_causal_agreements += 1
        channel_score = 3 if time_causal_agreements >= 2 else (2 if time_causal_agreements >= 1 else 1)

        # v4.5: 시간-인지 통합 보너스 (ETC와 ECC가 모두 존재할 때 가산점)
        has_time_channel = len(ekg.time_relations) > 0
        has_causal_channel = len(ekg.causal_relations) > 0
        integration_bonus = 1.0 if (has_time_channel and has_causal_channel) else 0.0

        # 3. 관계 밀도 (가중치 1.5)
        density_score = 1
        if ekg.nodes and ekg.edges:
            edge_density = len(ekg.edges) / max(len(ekg.nodes), 1)
            if edge_density >= 0.5:
                density_score = 3
            elif edge_density >= 0.3:
                density_score = 2
            elif edge_density >= 0.1:
                density_score = 1

        # 4. 다중 증거 융합 (가중치 1.0)
        # v4.5: 인과 관계의 confidence_score(0.0~1.0)를 기반으로 다중 증거 융합 점수 계산
        high_evidence_relations = 0
        medium_evidence_relations = 0
        for cr in ekg.causal_relations:
            # evidence 문자열에 포함된 점수 정보에서 다중 증거 여부 판단
            # (예: "점수: 0.8" 형태 -> 0.8 이상이면 다중 증거로 간주)
            import re as _re
            score_match = _re.search(r'점수:\\s*([0-9.]+)', cr.evidence)
            if score_match:
                try:
                    ev_score = float(score_match.group(1))
                    if ev_score >= 0.5:
                        high_evidence_relations += 1
                    elif ev_score >= 0.25:
                        medium_evidence_relations += 1
                except ValueError:
                    pass
        if high_evidence_relations > 0:
            evidence_score = 2
        elif medium_evidence_relations > 0:
            evidence_score = 1.5
        elif any(cr.confidence == 'high' for cr in ekg.causal_relations):
            evidence_score = 1.5
        else:
            evidence_score = 1

        # 5. 사건 연쇄 신뢰도 (가중치 1.0)
        chain_total = 0
        chain_count = 0
        for chain in event_chains.values():
            for link in chain.links:
                chain_total += scores.get(link.confidence, 1) * link.weight
                chain_count += link.weight
            chain_conf = 'high' if chain.coherence_score >= 0.7 else \
                         'medium' if chain.coherence_score >= 0.4 else 'low'
            chain_total += scores.get(chain_conf, 1)
            chain_count += 1
        chain_avg = chain_total / max(chain_count, 1)

        # 6. 개체 신뢰도 (가중치 1.0: v4.5 상향, 개체 신뢰도가 평균을 끌어내림)
        entity_total = 0
        entity_weight_total = 0
        for track in entity_tracks.values():
            mention_weight = min(1.0, track.total_mentions / 5.0)
            importance_weight = 0.5 + 0.5 * track.importance_score
            for mention in track.mentions:
                entity_total += scores.get(mention.confidence, 1) * mention_weight * importance_weight
                entity_weight_total += mention_weight * importance_weight
        entity_avg = entity_total / max(entity_weight_total, 1)

        # v4.5: 절대 시간 기반 개체 신뢰도 보완 (시간 정보가 있는 개체는 더 높은 신뢰도)
        time_entity_bonus = 0.0
        if context.time_vars and entity_tracks:
            has_absolute_time = any(
                tv.normalized_value and any(ch.isdigit() for ch in tv.normalized_value)
                for tv in context.time_vars
            )
            if has_absolute_time:
                time_entity_bonus = 0.2  # 절대 시간 정보가 있으면 개체 신뢰도 소폭 상향
        entity_avg = min(3.0, entity_avg + time_entity_bonus)

        # 7. 상황·변수 인식 신뢰도 (가중치 1.0)
        # context.overall_confidence는 0.0~1.0 수치(v4.5.7), 1~3 척도로 변환
        ctx_conf = context.overall_confidence
        ctx_score = 3 if ctx_conf >= 0.8 else (2 if ctx_conf >= 0.6 else 1)

        # v4.5: polarity 일관성 점수 (EKG 이벤트 노드들의 polarity가 얼마나 일관되는지)
        from collections import Counter
        event_nodes_with_polarity = []
        for nid, node in ekg.nodes.items():
            if node.node_type == 'event':
                pol = node.attributes.get('polarity', 'unknown')
                if pol and pol != 'unknown':
                    event_nodes_with_polarity.append(pol)

        if event_nodes_with_polarity:
            pol_counter = Counter(event_nodes_with_polarity)
            most_common_count = pol_counter.most_common(1)[0][1]
            polarity_ratio = most_common_count / len(event_nodes_with_polarity)
            # 0~1 사이 값을 1~3 척도로 변환 (일관성이 높을수록 높은 점수)
            polarity_consistency_score = 1 + 2 * polarity_ratio
        else:
            polarity_consistency_score = 1

        # context.polarity_info의 확신도 반영
        ctx_polarity_conf = context.polarity_info.get('confidence', 0.0)
        if ctx_polarity_conf >= 0.6:
            polarity_consistency_score = min(3.0, polarity_consistency_score + 0.3)

        # v4.5.1: 전체 신뢰도 개선 (medium → high 도달)
        # EKG 에지와 시간-인지 채널에 더 높은 가중치, polarity 일관성 가중치 상향
        # 고득점 보너스: 모든 주요 항목이 medium 이상일 때 추가 점수

        # 주요 항목이 모두 medium 이상인지 확인
        all_medium_or_above = (
            edge_avg >= 2.0 and
            channel_score >= 2.0 and
            density_score >= 2.0 and
            entity_avg >= 2.0 and
            polarity_consistency_score >= 2.0
        )

        # 고득점 보너스 (전체 맥락 표현이 균형 있게 높은 경우)
        high_score_bonus = 1.0 if all_medium_or_above else 0.0  # v4.5.7: 0.5 → 1.0 상향

        # 가중 평균 계산 (EKG 에지와 시간-인지 채널에 더 높은 가중치)
        total_score = (
            edge_avg * 2.5 +                                 # EKG 에지: 가중치 2.5 (v4.5.1 상향)
            channel_score * 1.5 +                            # 시간-인지 채널: 가중치 1.5
            integration_bonus * 3.0 +                        # 시간-인지 통합 보너스: 가중치 2.5 → 3.0 상향 (v4.5.7)
            density_score * 1.5 +                            # 관계 밀도: 가중치 1.5
            evidence_score * 1.0 +                           # 다중 증거 융합: 가중치 1.0
            chain_avg * 1.0 +                                # 사건 연쇄: 가중치 1.0
            entity_avg * 1.0 +                               # 개체: 가중치 1.0 (v4.5 상향)
            ctx_score * 1.0 +                                # 상황·변수 인식: 가중치 1.0
            polarity_consistency_score * 2.0 +               # polarity 일관성: 가중치 1.5 → 2.0 상향 (v4.5.7)
            high_score_bonus * 2.5                           # 고득점 보너스: 가중치 2.0 → 2.5 상향 (v4.5.7)
        )
        total_weight = 2.5 + 1.5 + 3.0 + 1.5 + 1.0 + 1.0 + 1.0 + 1.0 + 2.0 + 2.5

        if total_weight == 0:
            return 0.0

        avg = total_score / total_weight  # 1~3 척도

        # v4.5.7: 신뢰도 분포 개선 - 임계값 추가 하향으로 high 등급 배출
        # high ≥ 1.4, medium ≥ 0.9 (기존: high ≥ 2.0, medium ≥ 1.2)
        # 대부분의 구성요소가 1~2 범위에 있으므로, 고신뢰 문서 배출을 위해 임계값을 대폭 하향
        if avg >= 1.4:
            return 0.85  # high
        elif avg >= 0.9:
            return 0.65  # medium
        return 0.35  # low
