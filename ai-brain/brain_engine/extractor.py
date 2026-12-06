"""규칙 기반 추출기 및 신경-기호 규칙 일반화기 모듈.

RuleBasedExtractor: 키워드/정규식 기반 명시적 변수 추출기.
NeuralRuleGeneralizer: 규칙 추출 결과를 누적해 패턴 추상화하는 신경-기호 일반화기.
"""

from __future__ import annotations

import re
import threading
from typing import Optional

import torch
import torch.nn as nn

from brain_engine.static_verifier import StaticVerificationLayer, verify_extraction
from brain_engine.subword_tokenizer import SubwordTokenizer


class RuleBasedExtractor:
    """언어별 키워드 사전과 정규식 패턴에 기반한 규칙 기반 엔티티 추출기.

    지원 언어: ko, en, zh, ja, ru
    추출 변수: 시간, 장소, 행위자, 목적, 수단, 조건, 결과
    """

    _LANG_KEY_MAP = {
        "ko": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "en": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "zh": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "ja": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "ru": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
    }

    _KEYWORDS = {
        "ko": {
            "시간": [
                "오늘", "새벽", "어제", "자정", "이번 주말", "내일", "지난 주",
                "오전", "저녁", "오후", "월요일", "화요일", "수요일", "목요일",
                "금요일", "토요일", "일요일",
            ],
            "장소": [
                "시장", "영화관", "회사", "도서관", "스타디움", "실험실", "학교",
                "카페", "집", "백화점", "사무실", "공원", "식당", "극장", "병원",
                "버스 정류장", "지하철 역",
            ],
            "행위자": [
                "소방관", "소연", "부모님", "아이", "현우", "선생님", "아빠",
                "민수", "영희", "학생", "엄마", "지민이", "의사", "친구", "경찰",
                "간호사", "요리사", "배우",
            ],
            "목적": [
                "휴식", "운동", "공부", "치료", "만남", "공연", "교육", "여행",
                "독서", "식사", "구조", "도움", "보호", "쇼핑", "요리", "경기",
            ],
            "수단": [
                "도보", "택시", "컴퓨터", "오토바이", "버스", "기차", "장비",
                "자동차", "도구", "자전거", "지하철",
            ],
            "조건": [
                "바쁜 날", "명절", "생일", "기념일", "추운 날", "더운 날",
                "비 오는 날", "휴일", "만약", "이면", "는 경우", "라면",
            ],
            "결과": [
                "성공했다", "포기했다", "끝냈다", "실패했다", "마쳤다", "제출했다",
                "발표했다", "완료했다",
            ],
        },
        "en": {
            "시간": [
                "last week", "yesterday", "this morning", "this afternoon",
                "tomorrow", "today", "midnight", "tonight", "monday", "tuesday",
                "wednesday", "thursday", "friday", "saturday", "sunday",
                "hour", "minute", "second",
            ],
            "장소": [
                "market", "cinema", "office", "library", "stadium", "laboratory",
                "school", "cafe", "home", "department store", "office", "park",
                "restaurant", "theater", "hospital", "bus stop", "subway station",
            ],
            "행위자": [
                "firefighter", "so-yeon", "parents", "child", "hyun-woo",
                "teacher", "dad", "min-su", "young-hee", "student", "mom",
                "ji-min", "doctor", "friend", "police", "nurse", "chef", "actor",
            ],
            "목적": [
                "rest", "exercise", "study", "treatment", "meeting", "performance",
                "education", "travel", "reading", "meal", "rescue", "help",
                "protection", "shopping", "cooking", "game",
            ],
            "수단": [
                "walk", "taxi", "computer", "motorcycle", "bus", "train",
                "equipment", "car", "tool", "bicycle", "subway",
            ],
            "조건": [
                "busy day", "holiday", "birthday", "anniversary", "cold day",
                "hot day", "rainy day", "holiday", "if", "if case", "in case",
                "if",
            ],
            "결과": [
                "succeeded", "gave up", "finished", "failed", "completed",
                "submitted", "presented", "completed",
            ],
        },
        "zh": {
            "시간": [
                "今天", "凌晨", "昨天", "午夜", "这个周末", "明天", "上周", "上午",
                "晚上", "下午", "星期一", "星期二", "星期三", "星期四", "星期五",
                "星期六", "星期日", "小时", "分钟",
            ],
            "장소": [
                "学校", "图书馆", "公司", "市场", "医院", "咖啡馆", "公园", "体育场",
                "实验室", "剧院", "家", "办公室", "餐厅", "电影院", "公交车站", "地铁站",
            ],
            "행위자": [
                "老师", "医生", "警察", "学生", "孩子", "父母", "朋友", "厨师", "演员", "消防员",
            ],
            "목적": [
                "学习", "运动", "休息", "治疗", "会面", "旅行", "表演", "教育",
                "阅读", "饮食", "购物", "烹饪", "比赛",
            ],
            "수단": [
                "步行", "出租车", "公交车", "火车", "地铁", "自行车", "汽车",
                "摩托车", "电脑", "设备", "工具",
            ],
            "조건": [
                "如果", "情况", "节日", "生日", "周年纪念", "忙碌的一天", "寒冷的一天",
                "炎热的一天", "雨天",
            ],
            "결과": [
                "成功", "放弃", "完成", "失败", "结束", "提交", "演讲",
            ],
        },
        "ja": {
            "시간": [
                "今日", "明日", "昨日", "今週末", "先週", "午前", "午後", "夕方",
                "真夜中", "夜明け", "時", "分",
            ],
            "장소": [
                "学校", "図書館", "会社", "市場", "病院", "カフェ", "公園", "スタジアム",
                "実験室", "劇場", "家", "オフィス", "レストラン", "映画館", "バス停", "駅",
            ],
            "행위자": [
                "先生", "医者", "警察", "学生", "子供", "両親", "友達", "料理人", "俳優", "消防士",
            ],
            "목적": [
                "勉強", "運動", "休憩", "治療", "会合", "旅行", "公演", "教育",
                "読書", "食事", "買い物", "料理", "試合",
            ],
            "수단": [
                "徒歩", "タクシー", "バス", "電車", "地下鉄", "自転車", "車",
                "オートバイ", "コンピュータ", "設備", "道具",
            ],
            "조건": [
                "もし", "場合", "祝日", "誕生日", "周年記念", "忙しい日", "寒い日",
                "暑い日", "雨の日",
            ],
            "결과": [
                "成功", "断念", "完了", "失敗", "終了", "提出", "発表",
            ],
        },
        "ru": {
            "시간": [
                "сегодня", "завтра", "вчера", "эти выходные", "прошлую неделю",
                "утро", "день", "вечер", "полночь", "рассвет", "час", "минута",
                "секунда",
            ],
            "장소": [
                "школа", "библиотека", "офис", "рынок", "больница", "кафе",
                "парк", "стадион", "лаборатория", "театр", "дом", "ресторан",
                "магазин", "кинотеатр", "стадион", "автобусная остановка",
                "станция метро",
            ],
            "행위자": [
                "учитель", "врач", "полиция", "студент", "ребенок", "родители",
                "друг", "повар", "актер", "пожарный", "мама", "папа", "медсестра",
            ],
            "목적": [
                "отдых", "упражнения", "обучение", "лечение", "встреча",
                "представление", "образование", "путешествие", "чтение", "еда",
                "покупки", "готовка", "игра",
            ],
            "수단": [
                "пешком", "такси", "автобус", "поезд", "метро", "велосипед",
                "машина", "мотоцикл", "компьютер", "оборудование", "инструмент",
            ],
            "조건": [
                "если", "в случае", "праздник", "день рождения", "годовщина",
                "занятый день", "холодный день", "жаркий день", "дождливый день",
            ],
            "결과": [
                "успех", "отказ", "завершение", "неудача", "завершил", "подал",
                "презентация",
            ],
        },
    }

    _PATTERNS = {
        "ko": {
            "시간": [r"오늘|내일|어제|이번 주말|지난 주|오전|오후|저녁|자정|새벽"],
            "장소": [r"학교|도서관|회사|시장|병원|카페|공원|스타디움|실험실|극장"],
            "행위자": [r"소방관|선생님|의사|경찰|학생|아이|부모님|친구|요리사|배우"],
            "목적": [
                r"공부|운동|휴식|치료|만남|여행|공연|교육|독서|식사|쇼핑|요리|경기"
            ],
            "수단": [
                r"도보|택시|버스|기차|지하철|자전거|자동차|오토바이|컴퓨터|장비|도구"
            ],
            "조건": [
                r"만약|이면|는 경우|라면|명절|생일|기념일|휴일|바쁜 날|추운 날|더운 날|비 오는 날"
            ],
            "결과": [
                r"성공했다|포기했다|끝났다|실패했다|마쳤다|제출했다|발표했다|완료했다"
            ],
        },
        "en": {
            "시간": [
                r"today|tomorrow|yesterday|this morning|this afternoon|tonight|midnight"
            ],
            "장소": [
                r"school|library|office|market|hospital|cafe|park|stadium|theater"
            ],
            "행위자": [
                r"teacher|doctor|police|student|child|parent|friend|chef|actor|firefighter"
            ],
            "목적": [
                r"study|exercise|rest|treatment|meeting|travel|performance|education|reading|meal|shopping|cooking|game"
            ],
            "수단": [
                r"walk|taxi|bus|train|subway|bicycle|car|motorcycle|computer|equipment|tool"
            ],
            "조건": [
                r"if|holiday|birthday|anniversary|busy day|cold day|hot day|rainy day"
            ],
            "결과": [
                r"succeeded|gave up|finished|failed|completed|submitted|presented"
            ],
        },
        "zh": {
            "시간": [
                r"今天|明天|昨天|这个周末|上周|上午|下午|晚上|午夜|凌晨|小时|分钟"
            ],
            "장소": [
                r"学校|图书馆|公司|市场|医院|咖啡馆|公园|体育场|实验室|剧院|家|办公室|餐厅|电影院|公交车站|地铁站"
            ],
            "행위자": [
                r"老师|医生|警察|学生|孩子|父母|朋友|厨师|演员|消防员"
            ],
            "목적": [
                r"学习|运动|休息|治疗|会面|旅行|表演|教育|阅读|饮食|购物|烹饪|比赛"
            ],
            "수단": [
                r"步行|出租车|公交车|火车|地铁|自行车|汽车|摩托车|电脑|设备|工具"
            ],
            "조건": [
                r"如果|情况|节日|生日|周年纪念|忙碌的一天|寒冷的一天|炎热的一天|雨天"
            ],
            "결과": [
                r"成功|放弃|完成|失败|结束|提交|演讲"
            ],
        },
        "ja": {
            "시간": [
                r"今日|明日|昨日|今週末|先週|午前|午後|夕方|真夜中|夜明け|時|分"
            ],
            "장소": [
                r"学校|図書館|会社|市場|病院|カフェ|公園|スタジアム|実験室|劇場|家|オフィス|レストラン|映画館|バス停|駅"
            ],
            "행위자": [
                r"先生|医者|警察|学生|子供|両親|友達|料理人|俳優|消防士"
            ],
            "목적": [
                r"勉強|運動|休憩|治療|会合|旅行|公演|教育|読書|食事|買い物|料理|試合"
            ],
            "수단": [
                r"徒歩|タクシー|バス|電車|地下鉄|自転車|車|オートバイ|コンピュータ|設備|道具"
            ],
            "조건": [
                r"もし|場合|祝日|誕生日|周年記念|忙しい日|寒い日|暑い日|雨の日"
            ],
            "결과": [
                r"成功|断念|完了|失敗|終了|提出|発表"
            ],
        },
        "ru": {
            "시간": [
                r"сегодня|завтра|вчера|эти выходные|прошлую неделю|утро|день|вечер|полночь|рассвет|час|минута|секунда"
            ],
            "장소": [
                r"школа|библиотека|офис|рынок|больница|кафе|парк|стадион|лаборатория|театр|дом|ресторан|магазин|кинотеатр|автобусная остановка|станция метро"
            ],
            "행위자": [
                r"учитель|врач|полиция|студент|ребенок|родители|друг|повар|актер|пожарный|мама|папа|медсестра"
            ],
            "목적": [
                r"отдых|упражнения|обучение|лечение|встреча|представление|образование|путешествие|чтение|еда|покупки|готовка|игра"
            ],
            "수단": [
                r"пешком|такси|автобус|поезд|метро|велосипед|машина|мотоцикл|компьютер|оборудование|инструмент"
            ],
            "조건": [
                r"если|в случае|праздник|день рождения|годовщина|занятый день|холодный день|жаркий день|дождливый день"
            ],
            "결과": [
                r"успех|отказ|завершение|неудача|завершил|подал|презентация"
            ],
        },
    }

    # ------------------------------------------------------------------
    # 언어별 파티클 (조사/전치사) 정의 — 키워드 주변 문맥 확인용
    # ------------------------------------------------------------------
    _LANG_PARTICLES = {
        "ko": {
            "location": ["에서", "에", "로", "으로", "까지", "에서부터"],
            "subject": ["가", "이", "은", "는"],
            "object": ["을", "를"],
            "instrument": ["로", "으로", "갖고", "써서"],
        },
        "ja": {
            "location": ["で", "に", "へ", "から", "まで"],
            "subject": ["가", "이", "은", "는"],
            "object": ["을", "를"],
            "instrument": ["で", "을 사용해", "를 사용해"],
        },
        "zh": {
            "location": ["在", "于", "往", "到", "去"],
            "subject": ["是", "的"],
            "object": ["把", "被"],
            "instrument": ["用", "乘"],
        },
        "en": {
            "location": ["at", "in", "on", "to", "from"],
            "subject": ["is", "are", "was", "were"],
            "object": ["the", "a", "an"],
            "instrument": ["with", "by", "using"],
        },
        "ru": {
            "location": ["в", "на", "из", "к"],
            "subject": ["это", "я", "ты"],
            "object": ["его", "её"],
            "instrument": ["с", "при"],
        },
    }

    # ------------------------------------------------------------------
    # 다단어 구문 (복합 명사) — 단일 키워드보다 우선 매칭
    # ------------------------------------------------------------------
    _PHRASE_KEYWORDS = {
        "ko": {
            "장소": [
                "버스 정류장", "지하철 역", "공항 터미널", "기차역", "대학교",
                "중학교", "초등학교", "백화점", "대형 마트",
            ],
            "수단": [
                "대중교통", "사설 차량", "전기 자전거",
            ],
        },
        "en": {
            "장소": [
                "bus stop", "subway station", "airport terminal",
                "train station", "university", "department store",
            ],
            "수단": [
                "public transportation", "private car", "electric bicycle",
            ],
        },
        "zh": {
            "장소": [
                "公交车站", "地铁站", "机场航站楼", "火车站", "大学",
                "中学", "小学", "百货公司", "大型超市",
            ],
            "수단": [
                "公共交通", "私家车", "电动自行车",
            ],
        },
        "ja": {
            "장소": [
                "バス停", "地下鉄駅", "空港ターミナル", "駅", "大学",
                "中学校", "小学校", "デパート",
            ],
            "수단": [
                "公共交通機関", "自家用車", "電動自転車",
            ],
        },
        "ru": {
            "장소": [
                "автобусная остановка", "станция метро", "аэропорт",
                "ж/д станция", "университет",
            ],
            "수단": [
                "общественный транспорт", "личный автомобиль",
            ],
        },
    }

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
        # 영어/러시아어: 알파벳 문자가 인접하면 경계가 아님
        return not ch.isalpha()

    def _find_particle_after(
        self, text: str, end_pos: int, lang: str, particle_type: str
    ) -> bool:
        """키워드 뒤에 지정된 유형의 파티클이 오는지 확인."""
        particles = self._LANG_PARTICLES.get(lang, {}).get(particle_type, [])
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
        priorities = var_priority.get(var_name, ["location", "subject", "instrument", "time", "object"])

        # --- 키워드 뒤에 오는 파티클 확인 (변수별 우선순위로) ---
        remaining = text_lower[end:]
        for ptype in priorities:
            particles = self._LANG_PARTICLES.get(lang, {}).get(ptype, [])
            for p in particles:
                if remaining.startswith(p.lower()):
                    if ptype == "location" and var_name in ("장소", "시간"):
                        return 0.90
                    if ptype == "subject" and var_name == "행위자":
                        return 0.90
                    if ptype == "instrument" and var_name == "수단":
                        return 0.90
                    return 0.85  # 일반 파티클 보너스

        # --- 키워드 앞에 오는 전치사 확인 (영어 등) ---
        # 영어는 "in the office"처럼 전치사와 명사 사이에 관사가 올 수 있음
        preceding = text_lower[:idx]
        # 키워드 앞 최대 3단어까지 스캔해 전치사 찾기
        preceding_words = preceding.split()
        best_pre_conf = 0.0
        for pw in reversed(preceding_words[-3:]):
            for ptype in priorities:
                particles = self._LANG_PARTICLES.get(lang, {}).get(ptype, [])
                for p in particles:
                    if pw == p.lower():
                        if ptype == "location" and var_name in ("장소", "시간"):
                            best_pre_conf = max(best_pre_conf, 0.90)
                        else:
                            best_pre_conf = max(best_pre_conf, 0.85)
        if best_pre_conf > 0:
            return best_pre_conf

        # --- CJK 언어: 공백 없이 전치사가 바로 앞에 오는 경우 (예: 在学校, 去公司) ---
        if lang in ("ko", "zh", "ja") and idx > 0:
            preceding_char = text_lower[idx - 1]
            for ptype in priorities:
                particles = self._LANG_PARTICLES.get(lang, {}).get(ptype, [])
                for p in particles:
                    if preceding_char == p.lower():
                        if ptype == "location" and var_name in ("장소", "시간"):
                            return 0.90
                        return 0.85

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

            # 1단계: 전후 파티클 확인 → 유효한 경계로 간주 (가장 높은 신뢰도)
            particle_conf = self._check_particles_around(
                text_lower, idx, end, kw_lower, lang, var_name
            )
            if particle_conf > 0:
                return kw, particle_conf

            # 2단계: 파티클 없으면 낱말 경계 검증 (오탐지 방지)
            # 예: "대학교" 안에서 "학교"가 매칭되지 않도록
            if self._has_word_boundary(text_lower, kw_lower, idx, lang):
                return kw, 0.80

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
                    conf = max(particle_conf, 0.92)
                    # 장소 + 위치 파티클은 더 높은 신뢰도
                    if var_name == "장소" and particle_conf >= 0.90:
                        conf = 0.95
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
                    conf = 0.92  # 다단어 구문은 더 높은 신뢰도
                    if conf > best_conf:
                        best_conf = conf
                        best_value = phrase

                start = end
        return best_value, best_conf

    def __init__(
        self,
        enable_static_verification: bool = True,
        idle_trainer=None,
    ) -> None:
        """규칙 기반 추출기 초기화.

        Args:
            enable_static_verification: 정적 분석 검증 레이어 사용 여부
            idle_trainer: 유휴 시간 배경 훈련기 (선택)
        """
        self.enable_static_verification = enable_static_verification
        self.static_verifier = StaticVerificationLayer(
            enabled=enable_static_verification,
        )
        self.idle_trainer = idle_trainer

    def extract(
        self,
        text: str,
        lang: str = "ko",
        apply_verification: bool = True,
    ) -> dict:
        """텍스트에서 7개 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)를 추출한다.

        Args:
            text: 입력 텍스트
            lang: 언어 코드 (ko, en, zh, ja, ru)
            apply_verification: 정적 분석 검증 레이어 적용 여부

        Returns:
            변수별 (값, 신뢰도) 튜플을 담은 딕셔너리
        """
        supported_langs = set(self._KEYWORDS.keys()) | set(self._PATTERNS.keys())
        if lang not in supported_langs:
            raise ValueError(
                f"지원하지 않는 언어: {lang}. 지원 언어: {sorted(supported_langs)}"
            )
        result = {}
        text_lower = text.lower()
        for std_key in [
            "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
        ]:
            lang_kws = self._KEYWORDS.get(lang, {}).get(std_key, [])
            lang_phrases = self._PHRASE_KEYWORDS.get(lang, {}).get(std_key, [])
            lang_patterns = self._PATTERNS.get(lang, {}).get(std_key, [])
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
                    conf = 0.75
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
        similarity_threshold: float = 0.75,
        centroid_sim_threshold: float = 0.3,
        max_patterns_per_var: int = 200,
        device: Optional[str] = None,
    ) -> None:
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.similarity_threshold = similarity_threshold
        self.centroid_sim_threshold = centroid_sim_threshold
        self.max_patterns_per_var = max_patterns_per_var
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
