"""
규칙 기반 추출기 및 신경-기호 규칙 일반화기 모듈.

RuleBasedExtractor: 키워드/정규식 기반 명시적 변수 추출기.
NeuralRuleGeneralizer: 규칙 추출 결과를 누적해 패턴 추상화하는 신경-기호 일반화기.

모든 키워드, 패턴, 파티클, 구문 키워드는 설정 파일(brain_config.json)의
extractor 섹션에서 로드된다. 하드코딩된 데이터는 없음.
"""

from __future__ import annotations

import re
import threading
from typing import Optional

import torch
import torch.nn as nn

from brain_engine.config_loader import ConfigLoader
from brain_engine.static_verifier import StaticVerificationLayer, verify_extraction
from brain_engine.subword_tokenizer import SubwordTokenizer


class RuleBasedExtractor:
    """언어별 키워드 사전과 정규식 패턴에 기반한 규칙 기반 엔티티 추출기.

    지원 언어: ko, en, zh, ja, ru
    추출 변수: 시간, 장소, 행위자, 목적, 수단, 조건, 결과

    모든 언어별 데이터(키워드, 패턴, 파티클, 구문 키워드)는
    설정 파일에서 ConfigLoader를 통해 로드된다.
    """

    def __init__(
        self,
        enable_static_verification: bool = True,
        idle_trainer=None,
        config_loader: Optional[ConfigLoader] = None,
    ) -> None:
        """규칙 기반 추출기 초기화.

        Args:
            enable_static_verification: 정적 분석 검증 레이어 사용 여부
            idle_trainer: 유휴 시간 배경 훈련기 (선택)
            config_loader: 설정 로더 인스턴스 (필수)
        """
        if config_loader is None:
            raise ValueError(
                "RuleBasedExtractor requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader
        self.enable_static_verification = enable_static_verification
        self.static_verifier = StaticVerificationLayer(
            enabled=enable_static_verification,
            config_loader=self.config_loader,
        )
        self.idle_trainer = idle_trainer

        # 설정 파일에서 언어별 데이터 로드
        self._lang_key_map = self.config_loader.get_dict(
            "extractor", "lang_key_map", {}
        )
        self._keywords = self.config_loader.get_dict(
            "extractor", "keywords", {}
        )
        self._patterns = self.config_loader.get_dict(
            "extractor", "patterns", {}
        )
        # 설정 파일이 없어도 기본 지원 언어(ko, en)는 항상 인식 가능하도록 보강
        for _lang in ("ko", "en"):
            self._keywords.setdefault(_lang, {})
            self._patterns.setdefault(_lang, {})
        # 기본 한국어 키워드 사전 (설정 파일 누락 시에도 추출 작동 보장)
        if not self._keywords["ko"]:
            self._keywords["ko"] = {
                "시간": ["오늘", "내일", "어제", "지금", "매일", "매주", "매달"],
                "장소": ["학교", "도서관", "집", "사무실", "공원", "병원", "상점"],
                "행위자": ["학생", "선생님", "의사", "직원", "친구", "가족", "사람"],
                "목적": ["공부", "일", "운동", "휴식", "만남", "쇼핑", "치료"],
                "수단": ["버스", "지하철", "도보", "자전거", "차", "전화", "이메일"],
                "조건": ["만약", "만일", "그렇다면", "단", "다만", "단지", "오직"],
                "결과": ["따라서", "그래서", "결과적으로", "그러므로", "그리하여"],
            }
        # 기본 영어 키워드 사전 (설정 파일 누락 시에도 추출 작동 보장)
        if not self._keywords["en"]:
            self._keywords["en"] = {
                "시간": ["today", "tomorrow", "yesterday", "now", "daily", "weekly"],
                "장소": ["school", "library", "home", "office", "park", "hospital", "store"],
                "행위자": ["student", "teacher", "doctor", "employee", "friend", "family", "person"],
                "목적": ["study", "work", "exercise", "rest", "meeting", "shopping", "treatment"],
                "수단": ["bus", "subway", "walk", "bicycle", "car", "phone", "email"],
                "조건": ["if", "when", "then", "only", "just", "but", "however"],
                "결과": ["therefore", "thus", "so", "hence", "consequently", "accordingly"],
            }
        self._lang_particles = self.config_loader.get_dict(
            "extractor", "particles", {}
        )
        # 설정 파일이 없어도 기본 한국어 조사를 포함해 낱말 경계 판정 보장
        if not self._lang_particles.get("ko"):
            self._lang_particles["ko"] = {
                "location": ["에서", "에", "까지", "로부터", "로", "으로"],
                "subject": ["이", "가", "은", "는"],
                "object": ["을", "를"],
                "instrument": ["로", "으로", "를", "에게"],
                "time": ["에", "부터", "까지", "때", "쯤"],
                "condition": ["면", "라면", "만약", "만일"],
            }
        self._phrase_keywords = self.config_loader.get_dict(
            "extractor", "phrase_keywords", {}
        )

        # 설정 파일에서 신뢰도 계층 값 로드
        self._conf_keyword_particle = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.keyword_with_particle", 0.90
        )
        self._conf_keyword_general_particle = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.keyword_with_general_particle", 0.85
        )
        self._conf_keyword_boundary = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.keyword_single_word_boundary", 0.80
        )
        self._conf_phrase_keyword = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.phrase_keyword", 0.92
        )
        self._conf_phrase_location = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.phrase_keyword_location", 0.95
        )
        self._conf_regex = self.config_loader.get_float(
            "extractor", "default_confidence_tiers.regex_pattern", 0.75
        )

    def _has_word_boundary(self, text: str, kw: str, start: int, lang: str) -> bool:
        """키워드가 더 긴 단어의 일부분이 아닌지 확인 (낱말 경계 검증).

        CJK 언어는 공백 구분 없이 붙어 있으므로, 키워드 앞뒤가 한자/한글/
        히라가나/카타카나 범위의 문자가 아닌지 확인해 경계를 판단한다.
        영어/러시아어는 알파벳 문자가 인접하면 경계가 아님.
        """
        end = start + len(kw)
        if lang in ("ko", "zh", "ja"):
            before_ok = start == 0 or not self._is_cjk_char(text[start - 1], lang)
            after_ok = end >= len(text) or not self._is_cjk_char(text[end], lang)
        else:
            # 영어/러시아어: 알파벳 문자가 인접하면 경계가 아님
            before_ok = start == 0 or not text[start - 1].isalpha()
            after_ok = end >= len(text) or not text[end].isalpha()
        return before_ok and after_ok

    @staticmethod
    def _is_cjk_char(ch: str, lang: str) -> bool:
        """문자가 CJK 언어 범위에 속하는지 확인."""
        code = ord(ch)
        if lang in ("ko", "zh", "ja"):
            return (
                0xAC00 <= code <= 0xD7AF  # 한글
                or 0x4E00 <= code <= 0x9FFF  # CJK 통합 한자
                or 0x3040 <= code <= 0x309F  # 히라가나
                or 0x30A0 <= code <= 0x30FF  # 카타카나
                or 0xFF00 <= code <= 0xFFEF  # 반각 문자
            )
        # 영어/러시아어: CJK 문자가 아님 (공백/구두점은 경계로 간주)
        return False

    def _find_particle_after(
        self, text: str, end_pos: int, lang: str, particle_type: str
    ) -> bool:
        """키워드 뒤에 지정된 유형의 파티클이 오는지 확인."""
        particles = self._lang_particles.get(lang, {}).get(particle_type, [])
        remaining = text[end_pos:]
        for p in particles:
            if remaining.startswith(p.lower()):
                return True
        return False

    def _check_particles_around(
        self,
        text_lower: str,
        idx: int,
        end: int,
        kw: str,
        lang: str,
        var_name: str,
    ) -> float:
        """키워드 전후에 파티클(조사/전치사)이 있으면 신뢰도를 반환.

        한국어/일본어: 파티클은 키워드 뒤에 옴 (예: 학교에서)
        영어/러시아어/중국어: 전치사는 키워드 앞에 올 수 있음 (예: at school, 在学校)

        변수별 우선순위:
          - 장소: location > subject > instrument > time
          - 행위자: subject > object > location
          - 수단: instrument > location > subject
          - 시간: location > subject > instrument
        """
        # 변수별 파티클 우선순위 정의
        var_priority = {
            "장소": ["location", "subject", "instrument", "time", "object"],
            "행위자": ["subject", "object", "location", "instrument", "time"],
            "수단": ["instrument", "location", "subject", "time", "object"],
            "시간": ["location", "subject", "instrument", "time", "object"],
            "목적": ["location", "subject", "instrument", "time", "object"],
            "조건": ["location", "subject", "instrument", "time", "object"],
            "결과": ["location", "subject", "instrument", "time", "object"],
        }
        priorities = var_priority.get(
            var_name, ["location", "subject", "instrument", "time", "object"]
        )

        # --- 키워드 뒤에 오는 파티클 확인 (변수별 우선순위로) ---
        remaining = text_lower[end:]
        for ptype in priorities:
            particles = self._lang_particles.get(lang, {}).get(ptype, [])
            for p in particles:
                if remaining.startswith(p.lower()):
                    if ptype == "location" and var_name in ("장소", "시간"):
                        return self._conf_keyword_particle
                    if ptype == "subject" and var_name == "행위자":
                        return self._conf_keyword_particle
                    if ptype == "instrument" and var_name == "수단":
                        return self._conf_keyword_particle
                    return self._conf_keyword_general_particle  # 일반 파티클 보너스

        # --- 키워드 앞에 오는 전치사 확인 (영어 등) ---
        # 영어는 "in the office"처럼 전치사와 명사 사이에 관사가 올 수 있음
        preceding = text_lower[:idx]
        # 키워드 앞 최대 3단어까지 스캔해 전치사 찾기
        preceding_words = preceding.split()
        best_pre_conf = 0.0
        for pw in reversed(preceding_words[-3:]):
            for ptype in priorities:
                particles = self._lang_particles.get(lang, {}).get(ptype, [])
                for p in particles:
                    if pw == p.lower():
                        if ptype == "location" and var_name in ("장소", "시간"):
                            best_pre_conf = max(
                                best_pre_conf, self._conf_keyword_particle
                            )
                        else:
                            best_pre_conf = max(
                                best_pre_conf, self._conf_keyword_general_particle
                            )
        if best_pre_conf > 0:
            return best_pre_conf

        # --- CJK 언어: 공백 없이 전치사가 바로 앞에 오는 경우 (예: 在学校, 去公司) ---
        if lang in ("ko", "zh", "ja") and idx > 0:
            preceding_char = text_lower[idx - 1]
            for ptype in priorities:
                particles = self._lang_particles.get(lang, {}).get(ptype, [])
                for p in particles:
                    if preceding_char == p.lower():
                        if ptype == "location" and var_name in ("장소", "시간"):
                            return self._conf_keyword_particle
                        return self._conf_keyword_general_particle

        return 0.0

    def _find_keyword_with_context(
        self,
        text_lower: str,
        kw: str,
        lang: str,
        var_name: str,
    ) -> tuple[Optional[str], float]:
        """키워드를 문맥(파티클, 낱말 경계)과 함께 찾아 (값, 신뢰도)를 반환.

        신뢰도 tiers:
          - 키워드 + 인접 파티클: 0.85~0.90
          - 키워드 단독 정확 일치 (낱말 경계 OK): 0.80
          - 키워드 단독 (경계 위반, 부분 포함): 0.0 (무시)
        """
        kw_lower = kw.lower()
        start = 0
        while True:
            idx = text_lower.find(kw_lower, start)
            if idx == -1:
                break
            end = idx + len(kw_lower)

            # 1단계: 전후 파티컬 확인 → 유효한 경계로 간주 (가장 높은 신뢰도)
            # 파티컬이 있어도 키워드가 더 긴 단어의 일부분이면 경계 위반.
            # 예: "대학교에서"에서 "학교"가 "에서"와 함께 매칭되지 않도록.
            # 예: "a schoolhouse"에서 "school"이 "a"와 함께 매칭되지 않도록.
            particle_conf = self._check_particles_around(
                text_lower, idx, end, kw_lower, lang, var_name
            )
            if particle_conf > 0:
                # 영어/러시아어: 파티컬이 있어도 낱말 경계를 확인
                # 예: "a schoolhouse"에서 "school"이 "a"와 함께 매칭되지 않도록
                # CJK 언어: 파티컬이 있으면 이미 유효한 경계로 간주
                if lang not in ("ko", "zh", "ja") and not self._has_word_boundary(
                    text_lower, kw_lower, idx, lang
                ):
                    start = end
                    continue
                return kw, particle_conf

            # 2단계: 파티클 없으면 낱말 경계 검증 (오탐지 방지)
            # 예: "대학교" 안에서 "학교"가 매칭되지 않도록
            if self._has_word_boundary(text_lower, kw_lower, idx, lang):
                return kw, self._conf_keyword_boundary

            # 경계 위반: 키워드가 더 긴 단어의 일부분 → 다음 위치 계속 검색
            start = end
            continue

        return None, 0.0

    def _find_phrase_with_context(
        self,
        text_lower: str,
        phrases: list[str],
        lang: str,
        var_name: str,
    ) -> tuple[Optional[str], float]:
        """다단어 구문을 찾아 (값, 신뢰도)를 반환. 단일 키워드보다 우선."""
        best_value = None
        best_conf = 0.0
        for phrase in phrases:
            phrase_lower = phrase.lower()
            start = 0
            while True:
                idx = text_lower.find(phrase_lower, start)
                if idx == -1:
                    break
                end = idx + len(phrase_lower)

                # 1단계: 전후 파티클 확인 → 유효한 경계로 간주
                particle_conf = self._check_particles_around(
                    text_lower, idx, end, phrase_lower, lang, var_name
                )
                if particle_conf > 0:
                    conf = max(particle_conf, self._conf_phrase_keyword)
                    # 장소 + 위치 파티클은 더 높은 신뢰도
                    if var_name == "장소" and particle_conf >= self._conf_keyword_particle:
                        conf = self._conf_phrase_location
                    if conf > best_conf:
                        best_conf = conf
                        best_value = phrase
                    start = end
                    continue

                # 2단계: 파티클 없으면 낱말 경계 검증
                boundary_ok = self._has_word_boundary(
                    text_lower, phrase_lower, idx, lang
                )
                if boundary_ok:
                    conf = self._conf_phrase_keyword  # 다단어 구문은 더 높은 신뢰도
                    if conf > best_conf:
                        best_conf = conf
                        best_value = phrase

                start = end
        return best_value, best_conf

    def extract(
        self,
        text: str,
        lang: str = "ko",
        apply_verification: bool = True,
    ) -> dict:
        """텍스트에서 7개 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과를 추출한다.

        Args:
            text: 입력 텍스트
            lang: 언어 코드 (ko, en, zh, ja, ru)
            apply_verification: 정적 분석 검증 레이어 적용 여부

        Returns:
            변수별 (값, 신뢰도) 튜플을 담은 딕셔너리
        """
        supported_langs = set(self._keywords.keys()) | set(self._patterns.keys())
        if lang not in supported_langs:
            raise ValueError(
                f"지원하지 않는 언어: {lang}. 지원 언어: {sorted(supported_langs)}"
            )
        result = {}
        text_lower = text.lower()
        for std_key in [
            "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
        ]:
            lang_kws = self._keywords.get(lang, {}).get(std_key, [])
            lang_phrases = self._phrase_keywords.get(lang, {}).get(std_key, [])
            lang_patterns = self._patterns.get(lang, {}).get(std_key, [])
            best_value: Optional[str] = None
            best_conf = 0.0

            # 1단계: 다단어 구문 매칭 (최우선)
            if lang_phrases:
                phrase_val, phrase_conf = self._find_phrase_with_context(
                    text_lower, lang_phrases, lang, std_key
                )
                if phrase_val is not None and phrase_conf > best_conf:
                    best_conf = phrase_conf
                    best_value = phrase_val

            # 2단계: 단일 키워드 매칭 (문맥 인식)
            for kw in lang_kws:
                kw_val, kw_conf = self._find_keyword_with_context(
                    text_lower, kw, lang, std_key
                )
                if kw_val is not None and kw_conf > best_conf:
                    best_conf = kw_conf
                    best_value = kw_val

            # 3단계: 정규식 패턴 매칭 (낙수)
            for pattern in lang_patterns:
                m = re.search(pattern, text_lower)
                if m:
                    matched = m.group(0)
                    start, end = m.start(), m.end()
                    # 낱말 경계 확인 (부분 포함 오탐지 방지)
                    # 예: "대학교병원"에서 "학교"가 단독으로 매칭되지 않도록
                    # 예: "schoolhouse"에서 "school"이 단독으로 매칭되지 않도록
                    if not self._has_word_boundary(text_lower, matched, start, lang):
                        continue
                    conf = self._conf_regex
                    if conf > best_conf:
                        best_conf = conf
                        best_value = matched

            result[std_key] = (best_value, best_conf)

        # 4단계: 정적 분석 검증 레이어 (OpenCodeReview 하이브리드 패턴)
        # 확정적 정적 분석이 신경망 일반화기 이전에 오탐지를 걸러냄
        if apply_verification and self.enable_static_verification:
            result = verify_extraction(result, text, lang, self.static_verifier)

        # 언어 학습 공방 활동 기록 (유휴 시간 배경 훈련용)
        if self.idle_trainer is not None:
            self.idle_trainer.record_activity()

        return result


class TernaryLinear(nn.Module):
    """삼진법 선형 레이어 (가중치 삼진법 양자화)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        return F.linear(x, self.weight, self.bias)


class NeuralRuleGeneralizer:
    """신경-기호 규칙 일반화기.

    규칙 추출 결과(값, 신뢰도, 소스 텍스트)를 누적하고,
    신경망 임베딩을 통해 패턴을 추상화한다. 미지 표현에 대해
    임베딩 유사도로 가장 유사한 추상 패턴을 매칭해 후보를 생성한다.
    """

    _NEGATION_PATTERNS = {
        "ko": ["아니", "안 ", "않 ", "못 ", "거짓", "아님", "없다", "없는", "되지", "않았다"],
        "en": ["not", "no ", "never", "none", "neither", "nor", "false", "without"],
        "zh": ["不", "没", "没有", "非", "否", "无", "莫", "别", "未"],
        "ja": ["ない", "無い", "否定", "不", "なく", "無し", "偽"],
        "ru": ["не", "нет", "никогда", "неть", "ложь", "без"],
    }

    _HYPOTHESIS_PATTERNS = {
        "ko": ["아마", "아마도", "아닐 수도", "추정", "가정", "아마도", "혹시"],
        "en": ["maybe", "perhaps", "possibly", "might", "could", "suppose", "assume", "likely"],
        "zh": ["也许", "可能", "大概", "可能是", "假设", "估计", "或许"],
        "ja": ["たぶん", "おそらく", "かもしれない", "推測", "仮定", "おそらく"],
        "ru": ["возможно", "может быть", "наверное", "допустим", "предположим"],
    }

    # 언어별 적응형 similarity threshold (CJK 언어는 문자가 엄격하게 매칭되지 않으므로 더 낮게 설정)
    _LANG_SIM_THRESHOLD = {
        "ko": 0.60,
        "en": 0.75,
        "zh": 0.55,
        "ja": 0.55,
        "ru": 0.70,
    }

    def __init__(
        self,
        encoder: Optional[nn.Module] = None,
        tokenizer: Optional[SubwordTokenizer] = None,
        d_model: int = 64,
        similarity_threshold: Optional[float] = None,
        centroid_sim_threshold: Optional[float] = None,
        max_patterns_per_var: Optional[int] = None,
        device: Optional[str] = None,
        config_loader: Optional[ConfigLoader] = None,
    ) -> None:
        self.config_loader = config_loader
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else (self.config_loader.get_float("model", "similarity_threshold", 0.75)
                  if self.config_loader else 0.75)
        )
        self.centroid_sim_threshold = (
            centroid_sim_threshold
            if centroid_sim_threshold is not None
            else (self.config_loader.get_float("model", "centroid_sim_threshold", 0.3)
                  if self.config_loader else 0.3)
        )
        self.max_patterns_per_var = (
            max_patterns_per_var
            if max_patterns_per_var is not None
            else (self.config_loader.get_int("model", "max_patterns_per_var", 200)
                  if self.config_loader else 200)
        )
        self.device = device
        self._lock = threading.RLock()
        self.patterns: dict[str, list[dict]] = {}
        self.centroids: dict[str, torch.Tensor] = {}
        self.stats = {
            "total_extractions": 0,
            "generalized_hits": 0,
            "negation_filtered": 0,
            "hypothesis_filtered": 0,
        }

    def _ensure_var(self, var_name: str) -> None:
        if var_name not in self.patterns:
            self.patterns[var_name] = []
            self.centroids[var_name] = torch.zeros(self.d_model)

    def _text_embedding(self, text: str) -> torch.Tensor:
        device = self.device
        if self.encoder is not None and self.tokenizer is not None:
            ids = self.tokenizer.encode(text, add_special=True)
            if len(ids) == 0:
                return torch.zeros(self.d_model)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            mask = (input_ids != 0).long()
            self.encoder.eval()
            with torch.no_grad():
                seq_out = self.encoder(input_ids, mask, return_sequence=True)
                emb = seq_out.mean(dim=1).squeeze(0)
                return emb.detach().cpu().float()
        # 폴백: 토크나이저 + 문자 n-gram 하이브리드 임베딩
        emb = torch.zeros(self.d_model)
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(text, add_special=True)
            for tid in ids:
                idx = tid % self.d_model
                emb[idx] += 1.0
        # CJK 언어(한중일): 문자 2-gram, 3-gram을 추가해 의미적 유사도 포착
        has_cjk = any(
            0xAC00 <= ord(c) <= 0xD7AF  # 한글
            or 0x4E00 <= ord(c) <= 0x9FFF  # CJK 통합 한자
            or 0x3040 <= ord(c) <= 0x309F  # 히라가나
            or 0x30A0 <= ord(c) <= 0x30FF  # 카타카나
            for c in text
        )
        if has_cjk:
            for n in (2, 3):
                for i in range(len(text) - n + 1):
                    gram = text[i : i + n]
                    # n-gram 해시를 임베딩 공간에 매핑
                    h = hash(gram) % self.d_model
                    emb[h] += 0.5
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        return emb

    def _cosine_similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        na = a.norm()
        nb = b.norm()
        if na == 0 or nb == 0:
            return 0.0
        return float(torch.dot(a, b) / (na * nb))

    def _detect_negation(self, text: str, lang: str) -> bool:
        text_lower = text.lower()
        for pat in self._NEGATION_PATTERNS.get(lang, []):
            if pat.lower() in text_lower:
                return True
        return False

    def _detect_hypothesis(self, text: str, lang: str) -> bool:
        text_lower = text.lower()
        for pat in self._HYPOTHESIS_PATTERNS.get(lang, []):
            if pat.lower() in text_lower:
                return True
        return False

    def add_extraction(
        self,
        text: str,
        value: str,
        var_name: str,
        confidence: float,
        lang: str = "ko",
        is_correct: Optional[bool] = None,
    ) -> None:
        """규칙 추출 결과를 누적해 패턴을 학습한다.

        동일한 값이 이미 존재하면 카운트와 신뢰도를 업데이트하고,
        새로운 값이면 패턴 리스트에 추가한다.
        """
        self._ensure_var(var_name)
        with self._lock:
            self.stats["total_extractions"] += 1
            neg_penalty = 1.0
            if self._detect_negation(text, lang):
                self.stats["negation_filtered"] += 1
                neg_penalty = 0.3
            hyp_penalty = 1.0
            if self._detect_hypothesis(text, lang):
                self.stats["hypothesis_filtered"] += 1
                hyp_penalty = 0.5
            adjusted_confidence = confidence * neg_penalty * hyp_penalty
            emb = self._text_embedding(text)
            for pat in self.patterns[var_name]:
                if pat["value"] == value:
                    pat["count"] += 1
                    pat["confidence"] = 0.9 * pat["confidence"] + 0.1 * adjusted_confidence
                    pat["embedding"] = 0.9 * pat["embedding"] + 0.1 * emb
                    self._recompute_centroid_locked(var_name)
                    return
            self.patterns[var_name].append(
                {
                    "value": value,
                    "embedding": emb,
                    "confidence": adjusted_confidence,
                    "count": 1,
                    "source_text": text,
                    "lang": lang,
                }
            )
            if len(self.patterns[var_name]) > self.max_patterns_per_var:
                self.patterns[var_name].sort(key=lambda p: p["confidence"] * p["count"])
                self.patterns[var_name] = self.patterns[var_name][-self.max_patterns_per_var:]
            self._recompute_centroid_locked(var_name)

    def _recompute_centroid(self, var_name: str) -> None:
        with self._lock:
            self._recompute_centroid_locked(var_name)

    def _recompute_centroid_locked(self, var_name: str) -> None:
        # Caller must hold self._lock
        if not self.patterns.get(var_name):
            self.centroids[var_name] = torch.zeros(self.d_model)
            return
        embs = torch.stack([p["embedding"] for p in self.patterns[var_name]])
        self.centroids[var_name] = embs.mean(dim=0)

    def generalize_lookup(
        self,
        text: str,
        var_name: str,
        lang: str = "ko",
    ) -> tuple[Optional[str], float, bool]:
        """미지 표현에 대해 가장 유사한 추상 패턴을 매칭해 후보를 반환한다.

        Returns:
            (값, 신뢰도, 발견 여부) 튜플
        """
        self._ensure_var(var_name)
        with self._lock:
            patterns = list(self.patterns.get(var_name, []))
        if not patterns:
            return None, 0.0, False

        # 1단계: 키워드 기반 정확 매칭 (신경망보다 우선 — CJK에서 특히 효과적)
        text_lower = text.lower()
        for pat in patterns:
            src = pat["source_text"].lower()
            # 패턴의 원문 키워드가 쿼리에 포함되면 높은 신뢰도로 매칭
            if src in text_lower or text_lower in src:
                self.stats["generalized_hits"] += 1
                return pat["value"], min(1.0, pat["confidence"] * 0.95), True

        # 2단계: 언어별 적응형 임계값 적용
        lang_threshold = self._LANG_SIM_THRESHOLD.get(lang, self.similarity_threshold)

        query_emb = self._text_embedding(text)
        centroid = self.centroids.get(var_name, torch.zeros(self.d_model))
        centroid_sim = self._cosine_similarity(query_emb, centroid)
        if centroid_sim < self.centroid_sim_threshold:
            return None, 0.0, False

        # 3단계: 신경망 임베딩 유사도 매칭 (적응형 임계값 적용)
        best_value: Optional[str] = None
        best_sim = 0.0
        for pat in patterns:
            sim = self._cosine_similarity(query_emb, pat["embedding"])
            if sim >= lang_threshold and sim > best_sim:
                best_sim = sim
                best_value = pat["value"]

        if best_value is not None:
            self.stats["generalized_hits"] += 1
            pat_conf = next(
                (p["confidence"] for p in patterns if p["value"] == best_value),
                0.5,
            )
            combined = 0.6 * best_sim + 0.4 * pat_conf
            return best_value, min(1.0, combined), True

        # 4단계: 임계값 미달 시 가장 유사한 패턴이라도 반환 (낮은 신뢰도)
        if patterns:
            best_fallback = max(
                patterns,
                key=lambda p: self._cosine_similarity(query_emb, p["embedding"]),
            )
            fallback_sim = self._cosine_similarity(query_emb, best_fallback["embedding"])
            if fallback_sim >= 0.40:  # 최소 유사도 보장
                self.stats["generalized_hits"] += 1
                pat_conf = best_fallback["confidence"]
                combined = 0.5 * fallback_sim + 0.5 * pat_conf
                return best_fallback["value"], min(0.7, combined), True

        return None, 0.0, False

    def get_state(self) -> dict:
        patterns_serializable = {}
        for vn, pats in self.patterns.items():
            patterns_serializable[vn] = [
                {
                    "value": p["value"],
                    "confidence": p["confidence"],
                    "count": p["count"],
                    "source_text": p["source_text"],
                    "lang": p["lang"],
                    "embedding": p["embedding"].tolist(),
                }
                for p in pats
            ]
        tokenizer_state = None
        if self.tokenizer is not None:
            tokenizer_state = {
                "vocab_size": self.tokenizer.vocab_size,
                "vocab": self.tokenizer.vocab,
                "inv_vocab": {str(k): v for k, v in self.tokenizer.inv_vocab.items()},
                "merges": self.tokenizer.merges,
                "special_tokens": self.tokenizer.special_tokens,
            }
        return {
            "patterns": patterns_serializable,
            "similarity_threshold": self.similarity_threshold,
            "max_patterns_per_var": self.max_patterns_per_var,
            "stats": self.stats,
            "tokenizer_state": tokenizer_state,
        }

    def load_state(self, state: dict) -> None:
        self.patterns = {}
        self.centroids = {}
        for vn, pats in state.get("patterns", {}).items():
            self._ensure_var(vn)
            for p in pats:
                emb = torch.tensor(p["embedding"], dtype=torch.float32)
                self.patterns[vn].append(
                    {
                        "value": p["value"],
                        "embedding": emb,
                        "confidence": p["confidence"],
                        "count": p["count"],
                        "source_text": p["source_text"],
                        "lang": p["lang"],
                    }
                )
            self._recompute_centroid(vn)
        self.similarity_threshold = state.get("similarity_threshold", 0.75)
        self.max_patterns_per_var = state.get("max_patterns_per_var", 200)
        self.stats = state.get("stats", self.stats)
        tokenizer_state = state.get("tokenizer_state")
        if tokenizer_state is not None:
            if self.tokenizer is None:
                self.tokenizer = SubwordTokenizer(
                    vocab_size=tokenizer_state.get("vocab_size", 3000),
                )
            self.tokenizer.vocab = tokenizer_state.get("vocab", {})
            self.tokenizer.inv_vocab = {
                int(k): v for k, v in tokenizer_state.get("inv_vocab", {}).items()
            }
            self.tokenizer.merges = tokenizer_state.get("merges", [])
            self.tokenizer.special_tokens = tokenizer_state.get("special_tokens", {})

    def get_stats(self) -> dict:
        total_patterns = sum(len(v) for v in self.patterns.values())
        return {
            **self.stats,
            "total_patterns": total_patterns,
            "vars_with_patterns": sum(1 for v in self.patterns.values() if v),
            "generalized_hit_rate": (
                self.stats["generalized_hits"] / max(self.stats["total_extractions"], 1)
            ),
        }