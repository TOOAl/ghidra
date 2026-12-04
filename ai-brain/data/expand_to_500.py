"""
주석 데이터 500개 이상으로 확장 스크립트 (Expand to 500+)

기존 고품질 주석 데이터(200개)를 기반으로,
템플릿 기반 합성 데이터를 추가 생성하여 총 500개 이상으로 확장합니다.

언어별 목표: 100개씩 (ko, en, zh, ja, ru 각각 100개 = 총 500개)

실행 방법:
    python expand_to_500.py
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

_DATA_DIR = Path(__file__).resolve().parent
ANNOTATED_DIR = _DATA_DIR / "annotated"
OUTPUT_DIR = _DATA_DIR / "annotated"  # high_quality.jsonl에 직접 추가

# 언어별 변수명 매핑
LANG_VAR_NAMES = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
    "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
}

# 한국어 확장 패턴 (10개)
KO_PATTERNS = [
    {
        "template": "{시간}에 {행위자}가 {장소}에서 {수단}를 타고 {목적}를 했다.",
        "values": {
            "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후", "저녁", "새벽", "자정"],
            "행위자": ["지민이", "민수", "소연", "현우", "영희", "선생님", "부모님", "친구", "동생", "형"],
            "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원", "백화점", "영화관"],
            "수단": ["버스", "지하철", "자전거", "도보", "자동차", "기차", "택시", "오토바이"],
            "목적": ["공부", "운동", "쇼핑", "만남", "휴식", "식사", "독서", "여행", "산책", "게임"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가 {조건}에 {장소}에서 {목적}를 {결과}했다.",
        "values": {
            "행위자": ["소방관", "의사", "경찰", "엄마", "아빠", "아이", "학생", "간호사", "요리사", "배우"],
            "조건": ["비 오는 날", "더운 날", "추운 날", "바쁜 날", "휴일", "명절", "생일", "기념일"],
            "장소": ["병원", "학교", "집", "공원", "거리", "식당", "극장", "스타디움"],
            "목적": ["치료", "교육", "구조", "도움", "보호", "요리", "공연", "경기"],
            "결과": ["성공했다", "실패했다", "완료했다", "포기했다", "마쳤다", "끝냈다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가 {장소}에서 {수단}를 사용하여 {목적}를 {결과}했다.",
        "values": {
            "행위자": ["엔지니어", "디자이너", "개발자", "연구원", "분석가", "예술가", "작가", "음악가"],
            "장소": ["사무실", "실험실", "스튜디오", "현장", "현장", "창고", "공장", "작업실"],
            "수단": ["컴퓨터", "도구", "장비", "소프트웨어", "기계", "카메라", "악기", "붓"],
            "목적": ["개발", "설계", "분석", "제조", "테스트", "창작", "녹음", "그림"],
            "결과": ["완료했다", "성공했다", "제출했다", "발표했다", "출시했다", "전시했다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{시간}에 {행위자}가 {장소}에서 {목적}를 위해 {조건}를 기다렸다.",
        "values": {
            "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후", "저녁"],
            "행위자": ["지민이", "민수", "소연", "현우", "영희", "친구", "동생", "형", "자매", "아들"],
            "장소": ["버스 정류장", "지하철 역", "병원 앞", "학교 정문", "카페 앞", "극장 앞"],
            "목적": ["만남", "면회", "예약", "상담", "치료", "수업", "공연 관람"],
            "조건": ["버스", "지하철", "의사", "선생님", "친구", "예약 확인", "입장권"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가 {수단}로 {장소}에 가서 {목적}를 {결과}했다.",
        "values": {
            "행위자": ["할아버지", "할머니", "삼촌", "이모", "고모", "사촌", "이웃", "동료"],
            "수단": ["자동차", "택시", "기차", "버스", "지하철", "자전거", "도보", "오토바이"],
            "장소": ["시골", "도시", "바닷가", "산", "호수", "온천", "휴양지", "캠핑장"],
            "목적": ["휴가", "여행", "산책", "낚시", "캠핑", "등산", "수영", "피크닉"],
            "결과": ["즐겼다", "휴식했다", "사진 찍었다", "기억했다", "기록했다", "추억했다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{조건} 때 {행위자}가 {장소}에서 {수단}를 이용해 {목적}를 {결과}했다.",
        "values": {
            "조건": ["비 오는 날", "눈 오는 날", "바람 부는 날", "화창한 날", "흐린 날", "안개 낀 날"],
            "행위자": ["운전기사", "배달원", "우체부", "청소부", "경비원", "간호사", "요리사"],
            "장소": ["도로", "골목길", "건물", "상가", "아파트", "주차장", "교차로"],
            "수단": ["오토바이", "자전거", "자동차", "도보", "손수레", "카트"],
            "목적": ["배달", "우편", "청소", "경비", "이사", "운반", "수리"],
            "결과": ["완료했다", "배달했다", "전달했다", "청소했다", "수리했다", "옮겼다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}는 {목적}를 위해 {시간}에 {장소}로 {수단}를 타고 떠났다.",
        "values": {
            "행위자": ["여행자", "배낭여행자", "관광객", "출장객", "학생", "가족", "연인", "친구들"],
            "목적": ["관광", "탐험", "학습", "비즈니스", "휴양", "체험", "모험", "순례"],
            "시간": ["오늘", "내일", "이번 주말", "다음 주", "휴가 때", "명절 때", "방학 때"],
            "장소": ["제주도", "부산", "서울", "강릉", "제천", "안동", "경주", "여수"],
            "수단": ["KTX", "비행기", "버스", "자동차", "배", "자전거", "도보"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{장소}에서 {행위자}가 {수단}를 들고 {목적}를 {결과}했다.",
        "values": {
            "장소": ["집", "사무실", "학교", "카페", "도서관", "공원", "체육관", "스튜디오"],
            "행위자": ["작가", "화가", "사진작가", "음악가", "댄서", "요가 강사", "트레이너"],
            "수단": ["노트북", "캔버스", "카메라", "악기", "요가 매트", "덤벨", "노트", "펜"],
            "목적": ["작업", "창작", "연습", "운동", "공부", "명상", "기록", "촬영"],
            "결과": ["완성했다", "완료했다", "기록했다", "촬영했다", "공개했다", "발표했다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{시간}에 {행위자}가 {목적}를 위해 {장소}에서 {조건}를 만났다.",
        "values": {
            "시간": ["오늘", "어제", "내일", "이번 주말", "지난 주", "오전", "오후", "저녁", "새벽"],
            "행위자": ["대표이사", "매니저", "팀장", "직원", "고객", "파트너", "협력사", "투자자"],
            "목적": ["회의", "상담", "계약", "협상", "면담", "인터뷰", "발표", "브레인스토밍"],
            "장소": ["회의실", "카페", "식당", "호텔", "오피스", "라운지", "테라스", "옥상"],
            "조건": ["계약서", "제안서", "포트폴리오", "시제품", "샘플", "자료", "노트북"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가 {수단}를 통해 {목적}를 {장소}에서 {결과}했다.",
        "values": {
            "행위자": ["유튜버", "블로거", "인플루언서", "스트리머", "팟캐스터", "에디터"],
            "수단": ["스마트폰", "카메라", "마이크", "녹음기", "편집 프로그램", "노트북"],
            "목적": ["촬영", "녹음", "편집", "업로드", "생중계", "스트리밍"],
            "장소": ["스튜디오", "집", "카페", "공원", "거리", "이벤트 현장", "백스테이지"],
            "결과": ["올렸다", "공개했다", "방송했다", "공유했다", "게시했다", "스트리밍했다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
]

# 영어 확장 패턴 (10개)
EN_PATTERNS = [
    {
        "template": "{actor} went to {place} by {means} for {purpose} at {time}.",
        "values": {
            "time": ["yesterday", "today", "tomorrow", "last week", "this morning", "this afternoon", "tonight", "midnight"],
            "actor": ["John", "Sarah", "Mike", "Emma", "David", "Lisa", "teacher", "parent", "friend", "brother"],
            "place": ["school", "library", "park", "office", "market", "home", "cafe", "hospital", "mall", "cinema"],
            "means": ["bus", "train", "bicycle", "car", "walk", "taxi", "motorcycle", "subway"],
            "purpose": ["study", "shopping", "meeting", "rest", "lunch", "reading", "travel", "walking", "gaming"],
        },
        "types": {
            "time": "extractive", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
    {
        "template": "{actor} {result} {purpose} at {place} under {condition}.",
        "values": {
            "actor": ["firefighter", "doctor", "police", "teacher", "parent", "nurse", "chef", "actor"],
            "result": ["rescued", "helped", "taught", "saved", "protected", "cooked", "performed", "played"],
            "purpose": ["to save", "to help", "to teach", "to protect", "to cook", "to perform", "to play"],
            "place": ["hospital", "school", "street", "home", "restaurant", "theater", "stadium"],
            "condition": ["rainy day", "emergency", "busy time", "holiday", "birthday", "anniversary"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "not_mentioned", "condition": "extractive", "result": "abstractive",
        },
    },
    {
        "template": "{actor} used {means} at {place} to {purpose} and {result}.",
        "values": {
            "actor": ["engineer", "designer", "developer", "researcher", "analyst", "artist", "writer", "musician"],
            "means": ["computer", "tool", "equipment", "software", "machine", "camera", "instrument", "brush"],
            "place": ["office", "laboratory", "studio", "site", "warehouse", "factory", "workshop"],
            "purpose": ["develop", "design", "analyze", "manufacture", "test", "create", "record", "draw"],
            "result": ["completed", "succeeded", "submitted", "presented", "launched", "exhibited"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
    {
        "template": "At {time}, {actor} waited for {condition} at {place} for {purpose}.",
        "values": {
            "time": ["today", "yesterday", "tomorrow", "this weekend", "last week", "morning", "afternoon", "evening"],
            "actor": ["Jimin", "Minsu", "Soyeon", "Hyunwoo", "Younghee", "friend", "sibling", "brother", "sister", "son"],
            "condition": ["bus", "subway", "doctor", "teacher", "friend", "reservation", "ticket"],
            "place": ["bus stop", "subway station", "hospital entrance", "school gate", "cafe entrance", "theater entrance"],
            "purpose": ["meeting", "visiting", "reservation", "consultation", "treatment", "class", "watching performance"],
        },
        "types": {
            "time": "extractive", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "not_mentioned", "condition": "extractive", "result": "abstractive",
        },
    },
    {
        "template": "{actor} went to {place} by {means} for {purpose} and {result}.",
        "values": {
            "actor": ["grandfather", "grandmother", "uncle", "aunt", "cousin", "neighbor", "colleague"],
            "means": ["car", "taxi", "train", "bus", "subway", "bicycle", "walk", "motorcycle"],
            "place": ["countryside", "city", "beach", "mountain", "lake", "spa", "resort", "campsite"],
            "purpose": ["vacation", "travel", "walking", "fishing", "camping", "hiking", "swimming", "picnic"],
            "result": ["enjoyed", "rested", "took photos", "remembered", "recorded", "cherished"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
    {
        "template": "When {condition}, {actor} {result} {purpose} at {place} using {means}.",
        "values": {
            "condition": ["rainy day", "snowy day", "windy day", "sunny day", "cloudy day", "foggy day"],
            "actor": ["driver", "delivery person", "mail carrier", "cleaner", "guard", "nurse", "chef"],
            "place": ["road", "alley", "building", "mall", "apartment", "parking lot", "intersection"],
            "means": ["motorcycle", "bicycle", "car", "walk", "handcart", "cart"],
            "purpose": ["delivery", "mail", "cleaning", "security", "moving", "transportation", "repair"],
            "result": ["completed", "delivered", "transferred", "cleaned", "repaired", "moved"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "extractive", "result": "abstractive",
        },
    },
    {
        "template": "{actor} left for {place} by {means} at {time} for {purpose}.",
        "values": {
            "actor": ["traveler", "backpacker", "tourist", "business traveler", "student", "family", "couple", "friends"],
            "purpose": ["sightseeing", "exploration", "learning", "business", "retreat", "experience", "adventure", "pilgrimage"],
            "time": ["today", "tomorrow", "this weekend", "next week", "vacation", "holiday", "break"],
            "place": ["Jeju", "Busan", "Seoul", "Gangneung", "Jecheon", "Andong", "Gyeongju", "Yeosu"],
            "means": ["KTX", "airplane", "bus", "car", "ship", "bicycle", "walk"],
        },
        "types": {
            "time": "extractive", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
    {
        "template": "{actor} {result} {purpose} at {place} with {means}.",
        "values": {
            "place": ["home", "office", "school", "cafe", "library", "park", "gym", "studio"],
            "actor": ["writer", "painter", "photographer", "musician", "dancer", "yoga instructor", "trainer"],
            "means": ["laptop", "canvas", "camera", "instrument", "yoga mat", "dumbbell", "notebook", "pen"],
            "purpose": ["work", "creation", "practice", "exercise", "study", "meditation", "recording", "shooting"],
            "result": ["finished", "completed", "recorded", "shot", "published", "presented"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
    {
        "template": "At {time}, {actor} met {condition} at {place} for {purpose}.",
        "values": {
            "time": ["today", "yesterday", "tomorrow", "this weekend", "last week", "morning", "afternoon", "evening", "dawn"],
            "actor": ["CEO", "manager", "team leader", "employee", "customer", "partner", "collaborator", "investor"],
            "purpose": ["meeting", "consultation", "contract", "negotiation", "interview", "presentation", "brainstorming"],
            "place": ["conference room", "cafe", "restaurant", "hotel", "office", "lounge", "terrace", "rooftop"],
            "condition": ["contract", "proposal", "portfolio", "prototype", "sample", "material", "laptop"],
        },
        "types": {
            "time": "extractive", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "not_mentioned", "condition": "extractive", "result": "abstractive",
        },
    },
    {
        "template": "{actor} {result} {purpose} at {place} through {means}.",
        "values": {
            "actor": ["YouTuber", "blogger", "influencer", "streamer", "podcaster", "editor"],
            "means": ["smartphone", "camera", "microphone", "recorder", "editing software", "laptop"],
            "purpose": ["shooting", "recording", "editing", "uploading", "live streaming", "broadcasting"],
            "place": ["studio", "home", "cafe", "park", "street", "event venue", "backstage"],
            "result": ["uploaded", "released", "broadcasted", "shared", "posted", "streamed"],
        },
        "types": {
            "time": "not_mentioned", "place": "extractive", "actor": "extractive",
            "purpose": "abstractive", "means": "extractive", "condition": "not_mentioned", "result": "abstractive",
        },
    },
]

# 중국어 확장 패턴 (10개)
ZH_PATTERNS = [
    {
        "template": "{时间}，{행위자}在{장소}进行了{목적}。",
        "values": {
            "时间": ["昨天", "今天", "明天", "上周", "本周末", "上午", "下午", "晚上", "凌晨", "午夜"],
            "행위자": ["小明", "小红", "老师", "医生", "警察", "妈妈", "爸爸", "朋友", "弟弟", "哥哥"],
            "장소": ["学校", "图书馆", "公园", "超市", "公司", "家", "咖啡馆", "医院", "商场", "电影院"],
            "목적": ["学习", "运动", "购物", "会议", "休息", "阅读", "旅行", "散步", "游戏", "用餐"],
        },
        "types": {
            "时间": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}在{조건}에{장소}에서{목적}를{결과}했다。",
        "values": {
            "행위자": ["消防员", "医生", "警察", "妈妈", "爸爸", "孩子", "学生", "护士", "厨师", "演员"],
            "조건": ["下雨天", "炎热天", "寒冷天", "忙碌天", "假期", "节日", "生日", "纪念日"],
            "장소": ["医院", "学校", "家", "公园", "街道", "餐厅", "剧院", "体育场"],
            "목적": ["治疗", "教育", "救援", "帮助", "保护", "烹饪", "表演", "比赛"],
            "결과": ["成功了", "失败了", "完成了", "放弃了", "结束了"],
        },
        "types": {
            "时间": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가{수단}를 사용하여{장소}에서{목적}를{결과}했다。",
        "values": {
            "행위자": ["工程师", "设计师", "开发者", "研究员", "分析师", "艺术家", "作家", "音乐家"],
            "수단": ["电脑", "工具", "设备", "软件", "机器", "相机", "乐器", "画笔"],
            "장소": ["办公室", "实验室", "工作室", "现场", "仓库", "工厂", "工作间"],
            "목적": ["开发", "设计", "分析", "制造", "测试", "创作", "录音", "绘画"],
            "결과": ["完成了", "成功了", "提交了", "发表了", "发布了", "展出了"],
        },
        "types": {
            "时间": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{时间}에{행위자}가{장소}에서{목적}를 위해{조건}를 기다렸다。",
        "values": {
            "时间": ["今天", "昨天", "明天", "本周末", "上周", "上午", "下午", "晚上"],
            "행위자": ["小明", "敏秀", "소연", "현우", "영희", "친구", "동생", "형", "자매", "아들"],
            "장소": ["公交站", "地铁站", "医院门口", "学校大门", "咖啡馆门口", "剧院门口"],
            "목적": ["会见", "探访", "预约", "咨询", "治疗", "上课", "观看表演"],
            "조건": ["公交车", "地铁", "医生", "老师", "朋友", "预订确认", "门票"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가{수단}로{장소}에 가서{목적}를{결과}했다。",
        "values": {
            "행위자": ["祖父", "祖母", "叔叔", "阿姨", "堂兄弟", "邻居", "同事"],
            "수단": ["汽车", "出租车", "火车", "公交车", "地铁", "自行车", "步行", "摩托车"],
            "장소": ["乡下", "城市", "海边", "山", "湖泊", "温泉", "度假胜地", "露营地"],
            "목적": ["假期", "旅行", "散步", "钓鱼", "露营", "登山", "游泳", "野餐"],
            "결과": ["享受了", "休息了", "拍照了", "记住了", "记录了", "怀念了"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{조건} 때{행위자}가{장소}에서{수단}를 이용해{목적}를{결과}했다。",
        "values": {
            "조건": ["下雨天", "下雪天", "刮风天", "晴天", "阴天", "雾天"],
            "행위자": ["司机", "送货员", "邮递员", "清洁工", "保安", "护士", "厨师"],
            "장소": ["道路", "小巷", "建筑", "商场", "公寓", "停车场", "十字路口"],
            "수단": ["摩托车", "自行车", "汽车", "步行", "手推车", "购物车"],
            "목적": ["送货", "邮件", "清洁", "保安", "搬家", "运输", "维修"],
            "결과": ["完成了", "送达了", "传递了", "清洁了", "维修了", "搬运了"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}는{목적}를 위해{시간}에{장소}로{수단}를 타고 떠났다。",
        "values": {
            "행위자": ["旅行者", "背包客", "游客", "出差者", "学生", "家庭", "情侣", "朋友们"],
            "목적": ["观光", "探险", "学习", "商务", "疗养", "体验", "冒险", "朝圣"],
            "시간": ["今天", "明天", "本周末", "下周", "休假时", "节日时", "放假时"],
            "장소": ["济州岛", "釜山", "首尔", "江陵", "제천", "안동", "경주", "여수"],
            "수단": ["KTX", "飞机", "巴士", "汽车", "船", "自行车", "步行"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{장소}에서{행위자}가{수단}를 들고{목적}를{결과}했다。",
        "values": {
            "장소": ["家", "办公室", "学校", "咖啡馆", "图书馆", "公园", "健身房", "工作室"],
            "행위자": ["作家", "画家", "摄影师", "音乐家", "舞者", "瑜伽教练", "健身教练"],
            "수단": ["笔记本电脑", "画布", "相机", "乐器", "瑜伽垫", "哑铃", "笔记本", "钢笔"],
            "목적": ["工作", "创作", "练习", "锻炼", "学习", "冥想", "记录", "拍摄"],
            "결과": ["完成了", "完成了", "记录了", "拍摄了", "公开了", "发表了"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{시간}에{행위자}가{목적}를 위해{장소}에서{조건}를 만났다。",
        "values": {
            "시간": ["今天", "昨天", "明天", "本周末", "上周", "上午", "下午", "晚上", "凌晨"],
            "행위자": ["代表이사", "매니저", "팀장", "직원", "고객", "파트너", "협력사", "투자자"],
            "목적": ["회의", "상담", "계약", "협상", "면담", "인터뷰", "발표", "브레인스토밍"],
            "장소": ["회의실", "카페", "식당", "호텔", "오피스", "라운지", "테라스", "옥상"],
            "조건": ["계약서", "제안서", "포트폴리오", "시제품", "샘플", "자료", "노트북"],
        },
        "types": {
            "시간": "extractive", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{행위자}가{수단}를 통해{목적}를{장소}에서{결과}했다。",
        "values": {
            "행위자": ["유튜버", "블로거", "인플루언서", "스트리머", "팟캐스터", "에디터"],
            "수단": ["스마트폰", "카메라", "마이크", "녹음기", "편집 프로그램", "노트북"],
            "목적": ["촬영", "녹음", "편집", "업로드", "생중계", "스트리밍"],
            "장소": ["스튜디오", "집", "카페", "공원", "거리", "이벤트 현장", "백스테이지"],
            "결과": ["올렸다", "공개했다", "방송했다", "공유했다", "게시했다", "스트리밍했다"],
        },
        "types": {
            "시간": "not_mentioned", "장소": "extractive", "행위자": "extractive",
            "목적": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
]

# 일본어 확장 패턴 (10개)
JA_PATTERNS = [
    {
        "template": "{時間}に{行動者}が{場所}で{目的}をした。",
        "values": {
            "時間": ["昨日", "今日", "明日", "先週", "今週末", "午前", "午後", "夜", "深夜", "真夜中"],
            "行動者": ["ジミン", "ミンス", "ソヨン", "현우", "영희", "先生", "医者", "警察", "友達", "弟"],
            "場所": ["学校", "図書館", "公園", "市場", "会社", "家", "カフェ", "病院", "デパート", "映画館"],
            "目的": ["勉強", "運動", "買い物", "会議", "休息", "読書", "旅行", "散歩", "ゲーム", "食事"],
        },
        "types": {
            "時間": "extractive", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "not_mentioned", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{行動者}が{조건}에{場所}で{目的}を{결과}했다。",
        "values": {
            "行動者": ["消防士", "医者", "警察", "ママ", "パパ", "子供", "学生", "看護師", "シェフ", "俳優"],
            "조건": ["雨の日", "暑い日", "寒い日", "忙しい日", "休日", "祝日", "誕生日", "記念日"],
            "場所": ["病院", "学校", "家", "公園", "通り", "レストラン", "劇場", "スタジアム"],
            "目的": ["治療", "教育", "救助", "助け", "保護", "料理", "公演", "試合"],
            "결과": ["成功した", "失敗した", "完了した", "あきらめた", "終わった"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{行動者}が{수단}を使用して{場所}で{目的}を{결과}했다。",
        "values": {
            "行動者": ["エンジニア", "デザイナー", "開発者", "研究者", "アナリスト", "アーティスト", "作家", "音楽家"],
            "수단": ["コンピュータ", "道具", "機器", "ソフトウェア", "機械", "カメラ", "楽器", "筆"],
            "場所": ["オフィス", "実験室", "スタジオ", "現場", "倉庫", "工場", "作業場"],
            "目的": ["開発", "設計", "分析", "製造", "テスト", "創作", "録音", "絵画"],
            "결과": ["完了した", "成功した", "提出した", "発表した", "発売した", "展示した"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{時間}に{行動者}が{場所}で{目的}のために{조건}を待った。",
        "values": {
            "時間": ["今日", "昨日", "明日", "今週末", "先週", "午前", "午後", "夜"],
            "行動者": ["ジミン", "ミンス", "ソヨン", "현우", "영희", "友達", "弟", "兄", "姉", "息子"],
            "場所": ["バス停", "地下鉄駅", "病院の入り口", "学校の門", "カフェの入り口", "劇場の入り口"],
            "目的": ["会合", "面会", "予約", "相談", "治療", "授業", "観覧"],
            "조건": ["バス", "地下鉄", "医者", "先生", "友達", "予約確認", "入場券"],
        },
        "types": {
            "時間": "extractive", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{行動者}が{수단}で{場所}に行き{目的}を{결과}했다。",
        "values": {
            "行動者": ["祖父", "祖母", "おじさん", "おばさん", "いとこ", "隣人", "同僚"],
            "수단": ["車", "タクシー", "電車", "バス", "地下鉄", "自転車", "徒歩", "オートバイ"],
            "場所": ["田舎", "街", "海辺", "山", "湖", "温泉", "リゾート", "キャンプ場"],
            "目的": ["休暇", "旅行", "散歩", "釣り", "キャンプ", "登山", "水泳", "ピクニック"],
            "결과": ["楽しんだ", "休息した", "写真を撮った", "覚えた", "記録した", "思い出した"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{조건} 때{行動者}가{場所}에서{수단}を 이용해{目的}を{결과}했다。",
        "values": {
            "조건": ["雨の日", "雪の日", "風の日", "晴れの日", "曇りの日", "霧の日"],
            "行動者": ["運転手", "配達員", "郵便配達員", "掃除人", "警備員", "看護師", "料理人"],
            "場所": ["道路", "路地", "建物", "商店", "アパート", "駐車場", "交差点"],
            "수단": ["オートバイ", "自転車", "車", "徒歩", "手押し車", "カート"],
            "目的": ["配達", "郵便", "清掃", "警備", "引越し", "運搬", "修理"],
            "결과": ["完了した", "配達した", "伝達した", "清掃した", "修理した", "移動した"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{行動者}は{目的}のために{時間}に{場所}で{수단}を乗って出発した。",
        "values": {
            "行動者": ["旅行者", "バックパッカー", "観光客", "出張者", "学生", "家族", "カップル", "友達"],
            "目的": ["観光", "探検", "学習", "ビジネス", "療養", "体験", "冒険", "巡礼"],
            "時間": ["今日", "明日", "今週末", "来週", "休暇時", "祝日時", "休暇時"],
            "場所": ["済州島", "釜山", "ソウル", "江陵", "제천", "안동", "경주", "여수"],
            "수단": ["KTX", "飛行機", "バス", "車", "船", "自転車", "徒歩"],
        },
        "types": {
            "時間": "extractive", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{場所}で{行動者}が{수단}を持って{目的}を{결과}했다。",
        "values": {
            "場所": ["家", "オフィス", "学校", "カフェ", "図書館", "公園", "ジム", "スタジオ"],
            "行動者": ["作家", "画家", "写真家", "音楽家", "ダンサー", "ヨガインストラクター", "トレーナー"],
            "수단": ["ノートパソコン", "キャンバス", "カメラ", "楽器", "ヨガマット", "ダンベル", "ノート", "ペン"],
            "目的": ["仕事", "創作", "練習", "運動", "勉強", "瞑想", "記録", "撮影"],
            "결과": ["完成した", "完了した", "記録した", "撮影した", "公開した", "発表した"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
    {
        "template": "{時間}에{行動者}が{目的}のために{場所}で{조건}を会った。",
        "values": {
            "時間": ["今日", "昨日", "明日", "今週末", "先週", "午前", "午後", "夜", "深夜"],
            "행동자": ["代表이사", "매니저", "팀장", "직원", "고객", "파트너", "협력사", "투자자"],
            "목적": ["회의", "상담", "계약", "협상", "면담", "인터뷰", "발표", "브레인스토밍"],
            "장소": ["회의실", "카페", "식당", "호텔", "오피스", "ラウンジ", "テラス", "옥상"],
            "조건": ["계약서", "제안서", "포트폴리오", "시제품", "샘플", "자료", "ノートパソコン"],
        },
        "types": {
            "時間": "extractive", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "not_mentioned", "조건": "extractive", "결과": "abstractive",
        },
    },
    {
        "template": "{行動者}が{수단}を通じて{目的}を{場所}で{결과}했다。",
        "values": {
            "行動者": ["ユーチューバー", "ブロガー", "インフルエンサー", "ストリーマー", "ポッドキャスター", "エディター"],
            "수단": ["スマートフォン", "カメラ", "マイク", "レコーダー", "編集ソフト", "ノートパソコン"],
            "目的": ["撮影", "録音", "編集", "アップロード", "生配信", "放送"],
            "場所": ["スタジオ", "家", "カフェ", "公園", "通り", "イベント会場", "バックステージ"],
            "결과": ["アップロードした", "リリースした", "放送した", "シェアした", "投稿した", "ストリーミングした"],
        },
        "types": {
            "時間": "not_mentioned", "場所": "extractive", "행동자": "extractive",
            "目的": "abstractive", "수단": "extractive", "조건": "not_mentioned", "결과": "abstractive",
        },
    },
]

# 러시아어 확장 패턴 (10개)
RU_PATTERNS = [
    {
        "template": "{время} {актер} пошел в {место} для {цель}.",
        "values": {
            "время": ["Вчера", "Сегодня", "Завтра", "На прошлой неделе", "В эти выходные", "Утром", "Днем", "Вечером", "Ночью", "В полночь"],
            "актер": ["Чжомин", "Мини", "Учитель", "Врач", "Полиция", "Мама", "Папа", "Друг", "Брат", "Сын"],
            "место": ["школу", "библиотеку", "парк", "рынок", "офис", "дом", "кафе", "больницу", "торговый центр", "кинотеатр"],
            "цель": ["учиться", "отдыхать", "встречаться", "работать", "читать", "путешествовать", "гулять", "играть", "есть"],
        },
        "types": {
            "время": "extractive", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "not_mentioned", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} пошел в {место} при {условие} для {цель} и {результат}.",
        "values": {
            "актер": ["пожарный", "врач", "полиция", "мама", "папа", "ребенок", "студент", "медсестра", "повар", "актер"],
            "условие": ["дождливый день", "жаркий день", "холодный день", "загруженный день", "выходной", "праздник", "день рождения", "годовщина"],
            "место": ["больницу", "школу", "дом", "парк", "улицу", "ресторан", "театр", "стадион"],
            "цель": ["лечение", "образование", "спасение", "помощь", "защиту", "готовку", "выступление", "игру"],
            "результат": ["успех", "неудача", "завершение", "отказ", "конец"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "not_mentioned", "условие": "extractive", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} использовал {средство} в {место} для {цель} и {результат}.",
        "values": {
            "актер": ["инженер", "дизайнер", "разработчик", "исследователь", "аналитик", "художник", "писатель", "музыкант"],
            "средство": ["компьютер", "инструмент", "оборудование", "программное обеспечение", "машина", "камера", "инструмент", "кисть"],
            "место": ["офис", "лабораторию", "студию", "площадку", "склад", "завод", "мастерскую"],
            "цель": ["разработку", "проектирование", "анализ", "производство", "тестирование", "создание", "запись", "рисунок"],
            "результат": ["завершение", "успех", "представление", "запуск", "выставку"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
    {
        "template": "В {время} {актер} ждал {условие} в {место} для {цель}.",
        "values": {
            "время": ["Сегодня", "Вчера", "Завтра", "В эти выходные", "На прошлой неделе", "Утром", "Днем", "Вечером"],
            "актер": ["Чжомин", "Мини", "소연", "현우", "영희", "друг", "брат", "сестра", "сын"],
            "условие": ["автобус", "метро", "врач", "учитель", "друг", "бронь", "билет"],
            "место": ["остановку автобуса", "станцию метро", "вход в больницу", "шkolу", "вход в кафе", "вход в театр"],
            "цель": ["встречу", "посещение", "бронирование", "консультацию", "лечение", "урок", "просмотр представления"],
        },
        "types": {
            "время": "extractive", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "not_mentioned", "условие": "extractive", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} пошел в {место} на {средство} для {цель} и {результат}.",
        "values": {
            "актер": ["дедушка", "бабушка", "дядя", "тетя", "племянник", "сосед", "коллега"],
            "средство": ["машину", "такси", "поезд", "автобус", "метро", "велосипед", "пешком", "мотоцикл"],
            "место": ["деревушку", "город", "пляж", "гору", "озеро", "курорт", "лагерь"],
            "цель": ["отпуск", "путешествие", "прогулку", "рыбалку", "кемпинг", "поход", "плавание", "пикник"],
            "результат": ["насладился", "отдохнул", "сделал фото", "запомнил", "записал", "вспомнил"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
    {
        "template": "Когда {условие}, {актер} {результат} {цель} в {место} используя {средство}.",
        "values": {
            "условие": ["дождливый день", "снежный день", "ветреный день", "солнечный день", "облачный день", "туманный день"],
            "актер": ["водитель", "курьер", "почтальон", "уборщик", "охранник", "медсестра", "повар"],
            "место": ["дорогу", "переулок", "здание", "магазин", "квартиру", "парковку", "перекресток"],
            "средство": ["мотоцикл", "велосипед", "машину", "пешком", "ручную тележку", "тележку"],
            "цель": ["доставку", "почту", "уборку", "охрану", "переезд", "транспортировку", "ремонт"],
            "результат": ["завершил", "доставил", "передал", "убрал", "отремонтировал", "переместил"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "extractive", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} отправился в {место} на {средство} в {время} для {цель}.",
        "values": {
            "актер": ["путешественник", "рюкзачник", "турист", "деловой旅行者", "студента", "семья", "пара", "друзей"],
            "цель": ["осмотр достопримечательностей", "исследование", "обучение", "бизнес", "отдых", "опыт", "приключение", "паломничество"],
            "время": ["Сегодня", "Завтра", "В эти выходные", "На следующей неделе", "отпуск", "праздник", "каникулы"],
            "место": ["Чэджу", "Пусан", "Сеул", "Ганнун", "제천", "안동", "경주", "여수"],
            "средство": ["КТХ", "самолет", "автобус", "машину", "корабль", "велосипед", "пешком"],
        },
        "types": {
            "время": "extractive", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} {результат} {цель} в {место} с {средство}.",
        "values": {
            "место": ["дом", "офис", "школу", "кафе", "библиотеку", "парк", "спортзал", "студию"],
            "актер": ["писателя", "художника", "фотографа", "музыканта", "танцора", "инструктора йоги", "тренера"],
            "средство": ["ноутбук", "холст", "камеру", "инструмент", "коврик для йоги", "гирю", "блокнот", "ручку"],
            "цель": ["работу", "создание", "практику", "упражнения", "изучение", "медитацию", "запись", "съемку"],
            "результат": ["завершил", "закончил", "записал", "снял", "опубликовал", "представил"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
    {
        "template": "В {время} {актер} встретил {условие} в {место} для {цель}.",
        "values": {
            "время": ["Сегодня", "Вчера", "Завтра", "В эти выходные", "На прошлой неделе", "Утром", "Днем", "Вечером", "Ночью"],
            "актер": ["директор", "менеджер", "руководитель группы", "сотрудник", "клиент", "партнер", "сотрудник компании", "инвестор"],
            "цель": ["встречу", "консультацию", "договор", "переговоры", "собеседование", "презентацию", "мозговой штурм"],
            "место": ["конференц-зал", "кафе", "ресторан", "отель", "офис", "гостиную", "террасу", "крышу"],
            "условие": ["договор", "предложение", "портфолио", "прототип", "образец", "материал", "ноутбук"],
        },
        "types": {
            "время": "extractive", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "not_mentioned", "условие": "extractive", "результат": "abstractive",
        },
    },
    {
        "template": "{актер} {результат} {цель} в {место} через {средство}.",
        "values": {
            "актер": ["блогер", "влогер", "инфлюэнсер", "стример", "подкастер", "редактор"],
            "средство": ["смартфон", "камеру", "микрофон", "диктофон", "программу для монтажа", "ноутбук"],
            "цель": ["съемку", "запись", "монтаж", "загрузку", "трансляцию", "трансляцию в прямом эфире"],
            "место": ["студию", "дом", "кафе", "парк", "улицу", "место проведения мероприятия", "за кулисами"],
            "результат": ["загрузил", "выпустил", "транслировал", "поделился", "опубликовал", "транслировал в прямом эфире"],
        },
        "types": {
            "время": "not_mentioned", "место": "extractive", "актер": "extractive",
            "цель": "abstractive", "средство": "extractive", "условие": "not_mentioned", "результат": "abstractive",
        },
    },
]

ALL_PATTERNS = {
    "ko": KO_PATTERNS,
    "en": EN_PATTERNS,
    "zh": ZH_PATTERNS,
    "ja": JA_PATTERNS,
    "ru": RU_PATTERNS,
}


def load_existing_high_quality() -> dict[str, list[dict]]:
    """기존 고품질 주석 데이터를 로드합니다."""
    existing = {}
    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = ANNOTATED_DIR / f"{lang}_high_quality.jsonl"
        items = []
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
        existing[lang] = items
        print(f"  {lang.upper()}: {len(items)}개 기존 데이터")
    return existing


def generate_synthetic_data(
    language: str,
    existing_texts: set,
    target_count: int = 100,
    seed: int = 42,
) -> list[dict]:
    """
    특정 언어에 대한 합성 주석 데이터를 생성합니다.
    """
    rng = random.Random(seed)
    patterns = ALL_PATTERNS.get(language, [])
    var_names = LANG_VAR_NAMES.get(language, LANG_VAR_NAMES["ko"])

    generated = []
    item_counter = 1
    max_iterations = target_count * 20
    iteration = 0

    while len(generated) < target_count and iteration < max_iterations:
        iteration += 1
        pattern = rng.choice(patterns)

        selected_values = {}
        for vt in var_names:
            values = pattern["values"].get(vt, [])
            selected_values[vt] = rng.choice(values) if values else None

        text = pattern["template"]
        for vt in var_names:
            val = selected_values.get(vt)
            if val is not None:
                text = text.replace("{" + vt + "}", str(val))

        if text in existing_texts:
            continue

        annotation = {}
        for vt in var_names:
            val = selected_values.get(vt)
            var_type = pattern["types"].get(vt, "not_mentioned")

            if val is not None and var_type != "not_mentioned":
                annotation[vt] = {
                    "value": val,
                    "type": var_type,
                    "confidence": "HIGH" if var_type == "extractive" else "MEDIUM",
                    "reason": f"{language} 패턴 기반 생성",
                }
            else:
                annotation[vt] = {
                    "value": None,
                    "type": "not_mentioned",
                    "confidence": None,
                    "reason": "템플릿에서 해당 변수 없음",
                }

        item_id = f"{language}_synthetic_{item_counter:04d}"
        generated.append({
            "item_id": item_id,
            "text": text,
            "language": language,
            "variables": annotation,
            "source": "synthetic_expansion_v2",
            "annotated_by": "expand_to_500_v1",
            "annotated_at": datetime.now().isoformat(),
        })

        existing_texts.add(text)
        item_counter += 1

    print(f"  {language.upper()}: {len(generated)}개 합성 데이터 생성")
    return generated


def main():
    print("=" * 70)
    print("주석 데이터 500개 이상 확장 (Expand to 500+)")
    print("=" * 70)

    # 1. 기존 데이터 로드
    print("\n[1단계] 기존 고품질 주석 데이터 로드")
    print("-" * 70)
    existing = load_existing_high_quality()
    existing_total = sum(len(items) for items in existing.values())
    print(f"  기존 총계: {existing_total}개")

    # 2. 언어별 목표 개수 계산 (총 500개)
    target_per_lang = 100
    print(f"\n[2단계] 언어별 목표: {target_per_lang}개씩 (총 {target_per_lang * 5}개)")
    print("-" * 70)

    # 3. 합성 데이터 생성
    print("\n[3단계] 합성 데이터 생성")
    print("-" * 70)
    all_existing_texts = {
        lang: {item.get("text", "") for item in items}
        for lang, items in existing.items()
    }

    new_data = {}
    for lang in ("ko", "en", "zh", "ja", "ru"):
        existing_count = len(existing[lang])
        needed = max(0, target_per_lang - existing_count)
        if needed > 0:
            synthetic = generate_synthetic_data(
                lang,
                all_existing_texts[lang],
                target_count=needed,
                seed=42,
            )
            new_data[lang] = existing[lang] + synthetic
        else:
            new_data[lang] = existing[lang]

    # 4. 저장 (기존 high_quality.jsonl에 덮어쓰기)
    print("\n[4단계] 통합 데이터 저장")
    print("-" * 70)
    total = 0
    for lang, items in new_data.items():
        file_path = ANNOTATED_DIR / f"{lang}_high_quality.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        total += len(items)
        print(f"  ✅ {file_path} ({len(items)} 항목)")

    print(f"\n  총계: {total}개 (기존 {existing_total}개 + 신규 {total - existing_total}개)")

    # 5. 통계 출력
    print("\n" + "=" * 70)
    print("데이터 확장 완료!")
    print("=" * 70)
    for lang, items in new_data.items():
        print(f"  {lang.upper()}: {len(items)}개")
    print(f"  총계: {total}개")
    print("=" * 70)
    print("\n다음 단계: retrain_and_evaluate.py로 재학습 수행")


if __name__ == "__main__":
    main()
