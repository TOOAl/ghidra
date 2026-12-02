"""데이터 증강 모듈 (Data Augmentation).

기존 MULTILINGUAL_CORPUS의 200 문서를 기반으로, 동의어 대체, 문장 재구성,
구문 삽입·삭제 등을 통해 학습 데이터를 확대한다.

중요: 변형된 문장의 ground truth도 원본과 동일하게 매핑되어 생성되어야 하므로,
단순 텍스트 변형이 아니라 "어휘 치환 + ground truth 값 치환"을 함께 수행한다.

증강 기법:
1. 동의어/유사어 대체 (언어별 사전 기반)
2. 전치사구/조사구 삽입·삭제 (의미 보존 선에서)
3. 문장 구성 요소 순서 변경 (언어별 허용 범위 내에서)
4. 토큰 수준 경미한 노이즈 (오타 시뮬레이션, 선택적)

출력: 증강된 (텍스트, ground_truth) 샘플 리스트
"""

from __future__ import annotations

import copy
import random
from typing import Optional

from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS

# 랜덤 시드 고정
random.seed(42)


# ---------------------------------------------------------------------------
# 언어별 동의어 사전 (원본 값 -> 대체 후보 리스트)
# 키: 원본 단어/구, 값: 대체 후보 리스트
# ---------------------------------------------------------------------------

SYNONYM_DICTS: dict[str, dict[str, list[str]]] = {
    "en": {
        # 시간
        "Yesterday": ["Today", "Tomorrow", "Last week", "Next week"],
        "today": ["yesterday", "tomorrow"],
        # 장소
        "Seoul": ["Busan", "Tokyo", "Beijing", "New York"],
        "library": ["school", "office", "home", "park"],
        "market": ["store", "mall", "shop", "supermarket"],
        # 행위자
        "Minsoo Kim": ["Ji-soo Park", "Min-soo Kim", "Young-hee Lee", "Chul-soo Kim"],
        "Ji-soo Park": ["Minsoo Kim", "Min-soo Kim", "Young-hee Lee"],
        # 수단
        "bus": ["train", "taxi", "subway", "bike", "car"],
        "by bus": ["by train", "by taxi", "by subway", "by bike", "by car"],
        # 목적/결과 동사
        "borrow": ["read", "buy", "return", "study"],
        "read": ["borrow", "buy", "study"],
        "buy": ["borrow", "read", "return"],
    },
    "ko": {
        # 시간
        "어제": ["오늘", "내일", "지난주", "다음주"],
        "오늘": ["어제", "내일"],
        # 장소
        "서울": ["부산", "도쿄", "베이징", "뉴욕"],
        "도서관": ["학교", "사무실", "집", "공원"],
        "시장": ["가게", "몰", "상점", "슈퍼마켓"],
        # 행위자
        "김민수": ["지수파크", "민수김", "영희이", "철수김"],
        "지수파크": ["김민수", "민수김", "영희이"],
        # 수단
        "버스": ["기차", "택시", "지하철", "자전거", "차"],
        "버스를 타고": ["기차를 타고", "택시를 타고", "지하철을 타고"],
        # 목적/결과 동사
        "빌리다": ["읽다", "사다", "반납하다", "공부하다"],
        "읽다": ["빌리다", "사다", "공부하다"],
        "사다": ["빌리다", "읽다", "반납하다"],
    },
    "zh": {
        # 시간
        "昨天": ["今天", "明天", "上周", "下周"],
        "今天": ["昨天", "明天"],
        # 장소
        "首尔": ["釜山", "东京", "北京", "纽约"],
        "图书馆": ["学校", "办公室", "家", "公园"],
        "市场": ["商店", "商场", "店铺", "超市"],
        # 행위자
        "金民秀": ["朴志洙", "金民秀", "李英熙", "김철수"],
        "朴志洙": ["金民秀", "李英熙"],
        # 수단
        "巴士": ["火车", "出租车", "地铁", "自行车", "汽车"],
        "坐巴士": ["坐火车", "坐出租车", "坐地铁", "骑自行车"],
        # 목적/결과 동사
        "借书": ["读书", "买书", "还书", "学习"],
        "读书": ["借书", "买书", "学习"],
        "买书": ["借书", "读书", "还书"],
    },
    "ja": {
        # 시간
        "昨日": ["今日", "明日", "先週", "来週"],
        "今日": ["昨日", "明日"],
        # 장소
        "ソウル": ["釜山", "東京", "北京", "ニューヨーク"],
        "図書館": ["学校", "事務所", "家", "公園"],
        "市場": ["店", "モール", "商店", "スーパー"],
        # 행위자
        "キムミンス": ["パクジス", "キムミンス", "イヨンヒ", "김철수"],
        "パクジス": ["キムミンス", "イヨンヒ"],
        # 수단
        "バス": ["電車", "タクシー", "地下鉄", "自転車", "車"],
        "バスで": ["電車で", "タクシーで", "地下鉄で"],
        # 목적/결과 동사
        "借りた": ["読んだ", "買った", "返した", "勉強した"],
        "読んだ": ["借りた", "買った", "勉強した"],
        "買った": ["借りた", "読んだ", "返した"],
    },
    "ru": {
        # 시간
        "Вчера": ["Сегодня", "Завтра", "На прошлой неделе", "На следующей неделе"],
        "Сегодня": ["Вчера", "Завтра"],
        # 장소
        "Сеуле": ["Пусане", "Токио", "Пекине", "Нью-Йорке"],
        "библиотеку": ["школу", "офис", "дом", "парк"],
        "рынок": ["магазин", "торговый центр", "лавку", "супермаркет"],
        # 행위자
        "Ким Минсу": ["Пак Чи Су", "Ким Минсу", "Ли Ён希", "Чхоль수 Ким"],
        "Пак Чи Су": ["Ким Минсу", "Ли Ён希"],
        # 수단
        "автобусе": ["поезде", "такси", "метро", "велосипеде", "машине"],
        "на автобусе": ["на поезде", "на такси", "на метро", "на велосипеде"],
        # 목적/결과 동사
        "взять": ["прочитать", "купить", "вернуть", "изучить"],
        "прочитать": ["взять", "купить", "изучить"],
        "купить": ["взять", "прочитать", "вернуть"],
    },
}


# ---------------------------------------------------------------------------
# 증강 함수들
# ---------------------------------------------------------------------------


def _replace_synonyms(
    text: str,
    gt: dict[str, list[str]],
    lang: str,
    replacement_rate: float = 0.3,
) -> tuple[str, dict[str, list[str]]]:
    """
    동의어 사전을 기반으로 텍스트와 ground truth 값을 함께 치환한다.

    Args:
        text: 원본 텍스트
        gt: 원본 ground truth
        lang: 언어 코드
        replacement_rate: 치환할 단어 비율 (0~1)

    Returns:
        (변형된 텍스트, 변형된 ground truth)
    """
    synonyms = SYNONYM_DICTS.get(lang, {})
    if not synonyms:
        return text, gt

    new_text = text
    new_gt: dict[str, list[str]] = {k: list(v) for k, v in gt.items()}

    # 치환 가능한 원본 단어들을 수집 (텍스트에 등장하는 것만)
    candidates = [
        (orig, alts)
        for orig, alts in synonyms.items()
        if orig in text
    ]

    if not candidates:
        return text, gt

    # 무작위로 일부만 선택하여 치환 (과도한 변형 방지)
    num_to_replace = max(1, int(len(candidates) * replacement_rate))
    selected = random.sample(candidates, min(num_to_replace, len(candidates)))

    for orig, alts in selected:
        repl = random.choice(alts)
        new_text = new_text.replace(orig, repl)

        # ground truth 값에서도 동일하게 치환
        for var_type in new_gt:
            new_gt[var_type] = [
                val.replace(orig, repl) for val in new_gt[var_type]
            ]

    return new_text, new_gt


def _insert_prepositional_phrase(
    text: str,
    lang: str,
    insert_prob: float = 0.3,
) -> str:
    """
    문장에 의미 보존 선에서 전치사구/조사구를 추가한다.

    예: "어제 서울에서 김민수가..." → "어제 서울에서 김민수가 조용히..."
    """
    if random.random() > insert_prob:
        return text

    # 언어별 추가 가능한 구문
    additions: dict[str, list[str]] = {
        "en": [" quietly", " quickly", " carefully", " happily", " slowly"],
        "ko": [" 조용히", " 빠르게", " 신중하게", " 기쁘게", " 천천히"],
        "zh": [" 安静地", " 快速地", " 仔细地", " 高兴地", " 慢慢地"],
        "ja": [" 静かに", " 素早く", " 注意深く", " 楽しそうに", " ゆっくりと"],
        "ru": [" тихо", " быстро", " осторожно", " счастливо", " медленно"],
    }

    adds = additions.get(lang, [])
    if not adds:
        return text

    add = random.choice(adds)

    # 문장 끝에 추가 (가장 안전)
    if text.endswith("."):
        new_text = text[:-1] + add + "."
    else:
        new_text = text + add

    return new_text


def _shuffle_clause_order(
    text: str,
    lang: str,
    shuffle_prob: float = 0.2,
) -> str:
    """
    접속사로 연결된 절의 순서를 변경한다 (의미 보존 선에서).

    예: "어제 학교에서 공부하고 집에 왔다." → "집에 와서 어제 학교에서 공부했다."
    (완벽하지 않을 수 있으므로 낮은 확률로만 적용)
    """
    if random.random() > shuffle_prob:
        return text

    # 간단한 접속사 기반 분할
    connectors: dict[str, list[str]] = {
        "en": [" and ", " but ", " or ", " then "],
        "ko": [" 그리고 ", " 하지만 ", " 또는 ", " then "],
        "zh": [" 和 ", " 但是 ", " 或者 ", " 然后 "],
        "ja": [" と ", " しかし ", " あるいは ", " そして "],
        "ru": [" и ", " но ", " или ", " затем "],
    }

    conns = connectors.get(lang, [])
    if not conns:
        return text

    # 가장 먼저 등장하는 접속사로 분할
    for conn in conns:
        if conn in text:
            parts = text.split(conn, 1)
            if len(parts) == 2:
                # 순서 교환 (접속사 유지)
                return parts[1] + conn + parts[0]
            break

    return text


def augment_sample(
    text: str,
    gt: dict[str, list[str]],
    lang: str,
    num_augmentations: int = 3,
) -> list[tuple[str, dict[str, list[str]]]]:
    """
    하나의 샘플에 대해 여러 변형된 버전을 생성한다.

    Returns:
        [(변형된 텍스트, 변형된 ground truth), ...] 리스트
        원본 샘플은 포함하지 않음 (호출자가 원본과 함께 관리)
    """
    augmented: list[tuple[str, dict[str, list[str]]]] = []

    for _ in range(num_augmentations):
        new_text = text
        new_gt = copy.deepcopy(gt)

        # 1. 동의어 대체
        new_text, new_gt = _replace_synonyms(new_text, new_gt, lang, replacement_rate=0.3)

        # 2. 구문 삽입 (텍스트만, GT는 영향 없음)
        new_text = _insert_prepositional_phrase(new_text, lang, insert_prob=0.3)

        # 3. 절 순서 변경 (텍스트만, GT는 영향 없음 - 의미가 바뀔 수 있으므로 낮은 확률)
        new_text = _shuffle_clause_order(new_text, lang, shuffle_prob=0.15)

        # 원본과 너무 유사하면 스킵 (실질적 변형이 있어야 함)
        if new_text == text:
            continue

        augmented.append((new_text, new_gt))

    return augmented


def build_augmented_corpus(
    samples_per_original: int = 3,
    max_total: Optional[int] = None,
) -> list[dict]:
    """
    MULTILINGUAL_CORPUS의 모든 문서를 증강하여 새로운 학습 샘플 리스트를 생성한다.

    Returns:
        [{"text": str, "ground_truth": dict, "language": str, "augmented": bool}, ...]
    """
    all_samples: list[dict] = []

    # 원본 샘플 추가
    for lang, docs in MULTILINGUAL_CORPUS.items():
        for tc in docs:
            all_samples.append({
                "text": tc.text,
                "ground_truth": tc.ground_truth,
                "language": lang,
                "augmented": False,
            })

    # 증강 샘플 추가
    for lang, docs in MULTILINGUAL_CORPUS.items():
        for tc in docs:
            aug_samples = augment_sample(
                tc.text,
                tc.ground_truth,
                lang,
                num_augmentations=samples_per_original,
            )
            for aug_text, aug_gt in aug_samples:
                all_samples.append({
                    "text": aug_text,
                    "ground_truth": aug_gt,
                    "language": lang,
                    "augmented": True,
                })

    # 최대 개수 제한
    if max_total and len(all_samples) > max_total:
        random.shuffle(all_samples)
        all_samples = all_samples[:max_total]

    return all_samples


def print_augmentation_stats(samples: list[dict]) -> None:
    """증강 통계를 출력한다."""
    total = len(samples)
    original = sum(1 for s in samples if not s["augmented"])
    augmented = sum(1 for s in samples if s["augmented"])

    by_lang: dict[str, dict[str, int]] = {}
    for s in samples:
        lang = s["language"]
        if lang not in by_lang:
            by_lang[lang] = {"original": 0, "augmented": 0}
        if s["augmented"]:
            by_lang[lang]["augmented"] += 1
        else:
            by_lang[lang]["original"] += 1

    print("=" * 50)
    print("데이터 증강 통계")
    print("=" * 50)
    print(f"전체 샘플: {total}")
    print(f"원본: {original}, 증강: {augmented}")
    print(f"증강 배율: {total / original:.1f}x")
    print(f"\n언어별 분포:")
    for lang, counts in sorted(by_lang.items()):
        print(f"  {lang}: 원본 {counts['original']}, 증강 {counts['augmented']}, "
              f"합계 {counts['original'] + counts['augmented']}")
    print("=" * 50)


if __name__ == "__main__":
    samples = build_augmented_corpus(samples_per_original=3)
    print_augmentation_stats(samples)

    # 샘플 출력
    print("\n=== 증강 샘플 예시 (첫 5개) ===")
    for s in samples[:5]:
        tag = "증강" if s["augmented"] else "원본"
        print(f"[{tag}][{s['language']}] {s['text']}")
        print(f"  GT: {s['ground_truth']}")
