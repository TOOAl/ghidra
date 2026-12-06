"""
정적 분석 검증 레이어 (Static Analysis Verification Layer)

OpenCodeReview 하이브리드 아키텍처 패턴을 적용:
  - 최전선: 확정적 정적 분석 (확률 기반 아님, 수학적 검증)
  - 후방: 지능형 신경망 일반화 (확률 기반)

이 레이어는 RuleBasedExtractor의 추출 결과를 수신하여,
신경망 일반화기에 전달되기 전에 확정적 규칙으로 검증한다.
검증에 실패한 항목은 신뢰도를 낮추거나 무효화한다.

순수 Python/PyTorch 구현, 외부 의존 없음.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VerificationResult:
    """검증 결과.

    Attributes:
        var_name: 검증 대상 변수명
        value: 추출된 값
        original_confidence: 검증 전 신뢰도
        verified_confidence: 검증 후 신뢰도 (조정됨)
        is_valid: 검증 통과 여부
        reasons: 검증 사유 리스트
    """

    var_name: str
    value: Optional[str]
    original_confidence: float
    verified_confidence: float
    is_valid: bool
    reasons: list[str] = field(default_factory=list)


class StaticVerificationLayer:
    """확정적 정적 분석 검증 레이어.

    RuleBasedExtractor의 추출 결과를 검증하여,
    신경망 일반화기에 전달되기 전에 오탐지를 걸러낸다.

    모든 검증 규칙은 확률 기반이 아닌 확정적 규칙을 따른다.
    """

    # ------------------------------------------------------------------
    # 변수별 허용 문자 패턴 (정적 형식 검증용)
    # ------------------------------------------------------------------
    _VAR_FORMAT_PATTERNS = {
        "시간": [
            r"오늘|내일|어제|모레|이번 주말|지난 주|다음 주|지난주",
            r"오전|오후|저녁|새벽|자정|정오",
            r"월요일|화요일|수요일|목요일|금요일|토요일|일요일",
            r"\d+시|\d+분|\d+초",
            r"today|tomorrow|yesterday|morning|afternoon|evening|night|midnight",
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday",
            r"今天|明天|昨天|上午|下午|晚上|午夜|凌晨",
            r"今日|明日|昨日|午前|午後|夕方|真夜中|夜明け",
        ],
        "장소": [
            r"학교|도서관|회사|시장|병원|카페|공원|스타디움|극장|집|사무실|식당|백화점",
            r"버스 정류장|지하철 역|기차역|공항|공항 터미널|대학교|중학교|초등학교",
            r"school|library|office|market|hospital|cafe|park|stadium|theater|home|restaurant",
            r"bus stop|subway station|train station|airport|university|department store",
            r"学校|図書館|会社|病院|カフェ|公園|スタジアム|劇場|家|オフィス|レストラン|駅",
            r"버스정류장|지하철역|기차역|공항터미널",
            r"学校|图书馆|公司|市场|医院|咖啡馆|公园|体育场|剧院|家|办公室|餐厅|车站|大学|中学|小学",
        ],
        "행위자": [
            r"선생님|의사|경찰|학생|아이|부모님|친구|요리사|배우|소방관|간호사|현우|지민|민수|소연|현우|다은|태호|지우|서연",
            r"선생님|의사|경찰|학생|아이|부모님|친구|요리사|배우|소방관|간호사|아빠|엄마",
            r"teacher|doctor|police|student|child|parent|friend|chef|actor|firefighter|nurse|dad|mom",
            r"先生|医者|警察|学生|子供|両親|友達|料理人|俳優|消防士|看護師|パパ|ママ",
            r"선생님|의사|경찰|학생|아이|부모님|친구|요리사|배우|소방관|간호사|아빠|엄마",
            r"老师|医生|警察|学生|孩子|父母|朋友|厨师|演员|消防员|护士|爸爸|妈妈",
        ],
        "수단": [
            r"도보|택시|버스|기차|지하철|자전거|자동차|오토바이|컴퓨터|장비|도구|책|약|전화|운동기구",
            r"대중교통|사설 차량|전기 자전거",
            r"walk|taxi|bus|train|subway|bicycle|car|motorcycle|computer|equipment|tool|book|medicine|phone",
            r"public transportation|private car|electric bicycle",
            r"徒歩|タクシー|バス|電車|地下鉄|自転車|車|オートバイ|コンピュータ|設備|道具|本|薬|電話|運動器具",
            r"公共交通機関|自家用車|電動自転車",
            r"도보|택시|버스|기차|지하철|자전거|자동차|오토바이|컴퓨터|장비|도구|책|약|전화|운동기구",
            r"步行|出租车|公交车|火车|地铁|自行车|汽车|摩托车|电脑|设备|工具|书|药|电话|运动器材",
            r"公共交通|私家车|电动自行车",
        ],
        "목적": [
            r"공부|운동|휴식|치료|만남|여행|공연|교육|독서|식사|쇼핑|요리|경기",
            r"rest|exercise|study|treatment|meeting|performance|education|reading|meal|shopping|cooking|game",
            r"勉強|運動|休憩|治療|会合|旅行|公演|教育|読書|食事|買い物|料理|試合",
            r"学习|运动|休息|治疗|会面|旅行|表演|教育|阅读|饮食|购物|烹饪|比赛",
        ],
        "조건": [
            r"만약|이면|는 경우|라면|명절|생일|기념일|휴일|바쁜 날|추운 날|더운 날|비 오는 날",
            r"if|holiday|birthday|anniversary|busy day|cold day|hot day|rainy day",
            r"もし|場合|祝日|誕生日|周年記念|忙しい日|寒い日|暑い日|雨の日",
            r"如果|情况|节日|生日|周年纪念|忙碌的一天|寒冷的一天|炎热的一天|雨天",
        ],
        "결과": [
            r"성공했다|포기했다|끝났다|실패했다|마쳤다|제출했다|발표했다|완료했다",
            r"succeeded|gave up|finished|failed|completed|submitted|presented",
            r"成功|断念|完了|失敗|終了|提出|発表",
            r"成功|放弃|完成|失败|结束|提交|演讲",
        ],
    }

    # ------------------------------------------------------------------
    # 부정/가정 탐지 패턴 (언어별)
    # ------------------------------------------------------------------
    _NEGATION_PATTERNS = {
        "ko": [r"아니|안 |않 |못 |거짓|아님|없다| 없는|되지|않았다|않아|안가요|안 해요|않아요|못 가요|못 해요"],
        "en": [r"\bnot\b|\bno\b|\bnever\b|\bnone\b|\bneither\b|\bnor\b|\bfalse\b|\bwithout\b"],
        "zh": [r"不|没|没有|非|否|无|莫|别|未"],
        "ja": [r"ない|無い|否定|不|なく|無し|偽"],
        "ru": [r"не|нет|никогда|неть|ложь|без"],
    }

    _HYPOTHESIS_PATTERNS = {
        "ko": [r"아마|아마도|아닐 수도|추정|가정|혹시"],
        "en": [r"\bmaybe\b|\bperhaps\b|\bpossibly\b|\bmight\b|\bcould\b|\bsuppose\b|\bassume\b|\blikely\b"],
        "zh": [r"也许|可能|大概|可能是|假设|估计|或许"],
        "ja": [r"たぶん|おそらく|かもしれない|推測|仮定|おそらく"],
        "ru": [r"возможно|может быть|наверное|допустим|предположим"],
    }

    # ------------------------------------------------------------------
    # 변수 간 상호 배타성 (같은 값이 두 변수에 추출되면 suspicious)
    # ------------------------------------------------------------------
    _MUTUALLY_EXCLUSIVE_PAIRS = [
        ("장소", "행위자"),
        ("시간", "장소"),
        ("수단", "행위자"),
    ]

    def __init__(
        self,
        enabled: bool = True,
        min_confidence_threshold: float = 0.3,
        negation_penalty: float = 0.3,
        hypothesis_penalty: float = 0.5,
        format_mismatch_penalty: float = 0.4,
        cross_variable_penalty: float = 0.5,
    ) -> None:
        self.enabled = enabled
        self.min_confidence_threshold = min_confidence_threshold
        self.negation_penalty = negation_penalty
        self.hypothesis_penalty = hypothesis_penalty
        self.format_mismatch_penalty = format_mismatch_penalty
        self.cross_variable_penalty = cross_variable_penalty
        self._lock = threading.RLock()

        # 통계
        self.stats = {
            "total_verified": 0,
            "passed": 0,
            "failed": 0,
            "confidence_adjusted": 0,
        }

    # ------------------------------------------------------------------
    # 메인 검증 메서드
    # ------------------------------------------------------------------

    def verify(
        self,
        extraction_results: dict[str, tuple[Optional[str], float]],
        text: str,
        lang: str = "ko",
    ) -> dict[str, VerificationResult]:
        """추출 결과를 정적 분석으로 검증한다.

        Args:
            extraction_results: RuleBasedExtractor의 출력 (변수명 -> (값, 신뢰도))
            text: 원본 텍스트
            lang: 언어 코드

        Returns:
            변수명 -> VerificationResult 매핑
        """
        self.stats["total_verified"] += 1

        if not self.enabled:
            return {
                var: VerificationResult(
                    var_name=var,
                    value=val,
                    original_confidence=conf,
                    verified_confidence=conf,
                    is_valid=True,
                    reasons=["검증 레이어 비활성화"],
                )
                for var, (val, conf) in extraction_results.items()
            }

        text_lower = text.lower()
        results: dict[str, VerificationResult] = {}

        # 1단계: 개별 변수 검증
        individual_results: dict[str, VerificationResult] = {}
        for var_name, (value, confidence) in extraction_results.items():
            result = self._verify_single(
                var_name, value, confidence, text_lower, lang
            )
            individual_results[var_name] = result
            results[var_name] = result

        # 2단계: 교차 변수 일관성 검증
        self._verify_cross_variable_consistency(results, text_lower, lang)

        # 통계 업데이트 (락 보호)
        with self._lock:
            for result in results.values():
                if result.is_valid:
                    self.stats["passed"] += 1
                else:
                    self.stats["failed"] += 1
                if result.verified_confidence != result.original_confidence:
                    self.stats["confidence_adjusted"] += 1

        return results

    def _verify_single(
        self,
        var_name: str,
        value: Optional[str],
        confidence: float,
        text_lower: str,
        lang: str,
    ) -> VerificationResult:
        """단일 변수에 대한 정적 검증."""
        reasons: list[str] = []
        verified_confidence = confidence
        is_valid = True

        if value is None:
            return VerificationResult(
                var_name=var_name,
                value=None,
                original_confidence=confidence,
                verified_confidence=0.0,
                is_valid=False,
                reasons=["값 없음 (추출 실패)"],
            )

        # 1) 형식 검증: 변수별 허용 패턴과 일치하는지 확인
        format_ok = self._check_format(value, var_name)
        if not format_ok:
            verified_confidence *= self.format_mismatch_penalty
            reasons.append(f"형식 불일치: '{value}'는 {var_name} 패턴과 미일치")
            is_valid = False

        # 2) 부정 탐지: 텍스트에 부정 패턴이 있으면 신뢰도 대폭 하락
        if self._detect_negation(text_lower, lang, value):
            verified_confidence *= self.negation_penalty
            reasons.append("부정 표현 탐지: 추출 값이 부정 문맥에 있음")
            is_valid = False

        # 3) 가정 탐지: 가설적 표현이면 신뢰도 하락
        if self._detect_hypothesis(text_lower, lang, value):
            verified_confidence *= self.hypothesis_penalty
            reasons.append("가정 표현 탐지: 추출 값이 불확실 문맥에 있음")

        # 4) 임계값 검증: 조정된 신뢰도가 임계값 미만이면 무효화
        if verified_confidence < self.min_confidence_threshold:
            is_valid = False
            reasons.append(f"신뢰도 임계값 미달: {verified_confidence:.2f} < {self.min_confidence_threshold}")

        return VerificationResult(
            var_name=var_name,
            value=value if is_valid else None,
            original_confidence=confidence,
            verified_confidence=verified_confidence,
            is_valid=is_valid,
            reasons=reasons,
        )

    def _verify_cross_variable_consistency(
        self,
        results: dict[str, VerificationResult],
        text_lower: str,
        lang: str,
    ) -> None:
        """교차 변수 일관성 검증: 같은 값이 두 변수에 추출되면 suspicious."""
        for var_a, var_b in self._MUTUALLY_EXCLUSIVE_PAIRS:
            result_a = results.get(var_a)
            result_b = results.get(var_b)
            if (
                result_a is None
                or result_b is None
                or not result_a.is_valid
                or not result_b.is_valid
                or result_a.value is None
                or result_b.value is None
            ):
                continue
            if result_a.value == result_b.value:
                # 같은 값이 두 변수에 추출됨 → 둘 다 신뢰도 하향
                penalty = self.cross_variable_penalty
                result_a.verified_confidence *= penalty
                result_b.verified_confidence *= penalty
                result_a.reasons.append(
                    f"교차 변수 충돌: '{result_a.value}'가 {var_a}와 {var_b}에 중복 추출"
                )
                result_b.reasons.append(
                    f"교차 변수 충돌: '{result_b.value}'가 {var_b}와 {var_a}에 중복 추출"
                )
                # 임계값 재검사
                if result_a.verified_confidence < self.min_confidence_threshold:
                    result_a.is_valid = False
                    result_a.value = None
                if result_b.verified_confidence < self.min_confidence_threshold:
                    result_b.is_valid = False
                    result_b.value = None

    # ------------------------------------------------------------------
    # 개별 검증 규칙
    # ------------------------------------------------------------------

    def _check_format(self, value: str, var_name: str) -> bool:
        """값이 변수별 허용 형식 패턴과 일치하는지 확인."""
        patterns = self._VAR_FORMAT_PATTERNS.get(var_name, [])
        if not patterns:
            return True  # 패턴이 정의되지 않으면 통과
        value_lower = value.lower()
        return any(re.search(p, value_lower) for p in patterns)

    def _detect_negation(
        self, text_lower: str, lang: str, value: str
    ) -> bool:
        """추출 값 주변에 부정 표현이 있는지 확인."""
        patterns = self._NEGATION_PATTERNS.get(lang, [])
        if not patterns:
            return False
        # 값이 텍스트에 나타나는 위치를 찾고, 주변에 부정 표현이 있는지 확인
        idx = text_lower.find(value.lower())
        if idx == -1:
            return False
        # 값 앞뒤 20자 윈도우에서 부정 탐지
        start = max(0, idx - 20)
        end = min(len(text_lower), idx + len(value) + 20)
        window = text_lower[start:end]
        return any(re.search(p, window) for p in patterns)

    def _detect_hypothesis(
        self, text_lower: str, lang: str, value: str
    ) -> bool:
        """추출 값 주변에 가정 표현이 있는지 확인."""
        patterns = self._HYPOTHESIS_PATTERNS.get(lang, [])
        if not patterns:
            return False
        idx = text_lower.find(value.lower())
        if idx == -1:
            return False
        start = max(0, idx - 20)
        end = min(len(text_lower), idx + len(value) + 20)
        window = text_lower[start:end]
        return any(re.search(p, window) for p in patterns)

    # ------------------------------------------------------------------
    # 통계 및 유틸리티
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """검증 레이어 통계를 반환."""
        with self._lock:
            total = max(self.stats["total_verified"], 1)
            return {
                **self.stats,
                "pass_rate": self.stats["passed"] / total,
                "fail_rate": self.stats["failed"] / total,
                "adjustment_rate": self.stats["confidence_adjusted"] / total,
            }

    def reset_stats(self) -> None:
        """통계를 초기화한다."""
        with self._lock:
            self.stats = {
                "total_verified": 0,
                "passed": 0,
                "failed": 0,
                "confidence_adjusted": 0,
            }


# ------------------------------------------------------------------
# 편의 함수: RuleBasedExtractor 출력에 직접 적용
# ------------------------------------------------------------------


def verify_extraction(
    extraction_results: dict[str, tuple[Optional[str], float]],
    text: str,
    lang: str = "ko",
    verifier: Optional[StaticVerificationLayer] = None,
) -> dict[str, tuple[Optional[str], float]]:
    """추출 결과를 정적 분석 검증 레이어를 통과시킨 후,
    (값, 신뢰도) 딕셔너리 형태로 반환한다.

    Args:
        extraction_results: RuleBasedExtractor의 출력
        text: 원본 텍스트
        lang: 언어 코드
        verifier: 정적 검증 레이어 인스턴스 (None이면 새로 생성)

    Returns:
        검증된 (값, 신뢰도) 딕셔너리. 무효화된 항목은 (None, 0.0).
    """
    if verifier is None:
        verifier = StaticVerificationLayer()

    results = verifier.verify(extraction_results, text, lang)
    return {
        var: (result.value if result.is_valid else None, result.verified_confidence)
        for var, result in results.items()
    }


def get_verification_report(
    extraction_results: dict[str, tuple[Optional[str], float]],
    text: str,
    lang: str = "ko",
    verifier: Optional[StaticVerificationLayer] = None,
) -> dict[str, VerificationResult]:
    """상세 검증 보고서를 반환한다."""
    if verifier is None:
        verifier = StaticVerificationLayer()
    return verifier.verify(extraction_results, text, lang)
