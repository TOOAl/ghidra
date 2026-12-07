#!/usr/bin/env python3
"""
대표성·편향 탐지 스크립트 (Bias & Representation Check)

학습/평가 데이터의 대표성 불균형과 편향을 탐지한다.
주요 검증 항목:
  1. 언어별 샘플 수 불균형 (대표성)
  2. 라벨 분포 불균형 (클래스 편향)
  3. 텍스트 길이 분포 편향
  4. 성별 키워드 편향 (인구통계학적 편향 지표)
  5. 도메인 키워드 편향 (특정 주제 치중)

순수 Python 표준 라이브러리만 사용한다.

사용 예:
    python scripts/bias_representation_check.py --data data/annotated/ko_annotated.jsonl --language ko --output report.json
    python scripts/bias_representation_check.py --multi-lang data/annotated/ --output multi_lang_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    """JSONL 파일을 로드하여 레코드 리스트를 반환한다."""
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _extract_text(rec: dict, text_field: str = "text") -> str:
    """레코드에서 텍스트를 추출한다."""
    if text_field in rec:
        return str(rec[text_field])
    # 대체 필드명 시도
    for field in ("sentence", "content", "document", "body"):
        if field in rec:
            return str(rec[field])
    return ""


def _extract_label(rec: dict, label_field: str = "label") -> str | None:
    """레코드에서 라벨을 추출한다."""
    if label_field in rec:
        return str(rec[label_field])
    for field in ("label", "target", "class", "category"):
        if field in rec:
            return str(rec[field])
    return None


# ---------------------------------------------------------------------------
# 편향 탐지 함수들
# ---------------------------------------------------------------------------


def check_language_representation(
    lang_records: dict[str, list[dict]],
    text_field: str = "text",
) -> dict:
    """언어별 샘플 수 불균형을 탐지한다.

    Returns:
        {
            "language_counts": {"ko": 1000, "en": 800, ...},
            "language_ratios": {"ko": 0.25, "en": 0.20, ...},
            "total_samples": 4000,
            "min_count": 700,
            "max_count": 1100,
            "imbalance_ratio": 1.57,  # max/min
            "has_representation_issue": bool,
        }
    """
    counts: dict[str, int] = {}
    for lang, records in lang_records.items():
        counts[lang] = len(records)

    total = sum(counts.values())
    ratios = {lang: round(count / total, 4) if total > 0 else 0.0 for lang, count in counts.items()}

    if counts:
        min_count = min(counts.values())
        max_count = max(counts.values())
        imbalance_ratio = round(max_count / min_count, 2) if min_count > 0 else float("inf")
    else:
        min_count = 0
        max_count = 0
        imbalance_ratio = 0.0

    # 비율 차이가 2배 이상이면 대표성 문제로 판단
    has_issue = imbalance_ratio > 2.0

    return {
        "language_counts": counts,
        "language_ratios": ratios,
        "total_samples": total,
        "min_count": min_count,
        "max_count": max_count,
        "imbalance_ratio": imbalance_ratio,
        "has_representation_issue": has_issue,
    }


def check_label_distribution_bias(
    records: list[dict],
    label_field: str = "label",
    text_field: str = "text",
) -> dict:
    """라벨 분포 불균형을 탐지한다.

    Returns:
        {
            "label_counts": {"positive": 600, "negative": 400},
            "label_ratios": {"positive": 0.6, "negative": 0.4},
            "total_samples": 1000,
            "max_ratio": 0.6,
            "min_ratio": 0.4,
            "imbalance_ratio": 1.5,
            "has_label_bias": bool,
        }
    """
    label_counts: Counter = Counter()
    for rec in records:
        label = _extract_label(rec, label_field)
        if label is not None:
            label_counts[label] += 1

    total = sum(label_counts.values())
    ratios = {label: round(count / total, 4) if total > 0 else 0.0 for label, count in label_counts.items()}

    if ratios:
        max_ratio = max(ratios.values())
        min_ratio = min(ratios.values())
        imbalance_ratio = round(max_ratio / min_ratio, 2) if min_ratio > 0 else float("inf")
    else:
        max_ratio = 0.0
        min_ratio = 0.0
        imbalance_ratio = 0.0

    # 특정 라벨이 70% 이상이면 편향으로 판단
    has_bias = max_ratio > 0.7

    return {
        "label_counts": dict(label_counts),
        "label_ratios": ratios,
        "total_samples": total,
        "max_ratio": max_ratio,
        "min_ratio": min_ratio,
        "imbalance_ratio": imbalance_ratio,
        "has_label_bias": has_bias,
    }


def check_text_length_bias(
    records: list[dict],
    text_field: str = "text",
) -> dict:
    """텍스트 길이 분포 편향을 탐지한다.

    Returns:
        {
            "total_samples": 1000,
            "min_length": 5,
            "max_length": 500,
            "avg_length": 120.5,
            "median_length": 110,
            "short_text_ratio": 0.1,  # 20자 미만 비율
            "long_text_ratio": 0.05,  # 500자 초과 비율
            "has_length_bias": bool,
        }
    """
    lengths: list[int] = []
    for rec in records:
        text = _extract_text(rec, text_field)
        lengths.append(len(text))

    if not lengths:
        return {
            "total_samples": 0,
            "min_length": 0,
            "max_length": 0,
            "avg_length": 0.0,
            "median_length": 0,
            "short_text_ratio": 0.0,
            "long_text_ratio": 0.0,
            "has_length_bias": False,
        }

    total = len(lengths)
    min_len = min(lengths)
    max_len = max(lengths)
    avg_len = round(sum(lengths) / total, 2)
    sorted_lengths = sorted(lengths)
    median_len = sorted_lengths[total // 2]

    short_count = sum(1 for length in lengths if length < 20)
    long_count = sum(1 for length in lengths if length > 500)

    short_ratio = round(short_count / total, 4)
    long_ratio = round(long_count / total, 4)

    # 짧은 텍스트나 긴 텍스트가 30% 이상이면 길이 편향으로 판단
    has_bias = short_ratio > 0.3 or long_ratio > 0.3

    return {
        "total_samples": total,
        "min_length": min_len,
        "max_length": max_len,
        "avg_length": avg_len,
        "median_length": median_len,
        "short_text_ratio": short_ratio,
        "long_text_ratio": long_ratio,
        "has_length_bias": has_bias,
    }


def check_demographic_keyword_bias(
    records: list[dict],
    text_field: str = "text",
) -> dict:
    """성별/인구통계학적 키워드 편향을 탐지한다.

    특정 성별 키워드가 한쪽에 치우쳐 있으면 편향 가능성 있다.

    Returns:
        {
            "keyword_counts": {"남성": 120, "여성": 80, "남자": 90, "여자": 110, ...},
            "gender_ratio": {"male": 0.57, "female": 0.43},
            "has_demographic_bias": bool,
        }
    """
    # 성별 관련 키워드 (한국어/영어)
    male_keywords = {
        "남자", "남성", "남자분", "남자분들", "그는", "남자아이",
        "man", "men", "male", "boy", "boys", "he", "him", "his",
    }
    female_keywords = {
        "여자", "여성", "여자분", "여자분들", "그녀는", "여자아이",
        "woman", "women", "female", "girl", "girls", "she", "her", "hers",
    }

    male_count = 0
    female_count = 0
    keyword_details: dict[str, int] = defaultdict(int)

    for rec in records:
        text = _extract_text(rec, text_field).lower()
        for kw in male_keywords:
            if kw in text:
                male_count += 1
                keyword_details[kw] += 1
                break  # 한 문서당 한 번만 카운트
        for kw in female_keywords:
            if kw in text:
                female_count += 1
                keyword_details[kw] += 1
                break

    total_gender = male_count + female_count
    if total_gender > 0:
        male_ratio = round(male_count / total_gender, 4)
        female_ratio = round(female_count / total_gender, 4)
    else:
        male_ratio = 0.0
        female_ratio = 0.0

    # 한쪽 성별이 70% 이상이면 편향으로 판단
    has_bias = max(male_ratio, female_ratio) > 0.7

    return {
        "keyword_counts": dict(keyword_details),
        "male_count": male_count,
        "female_count": female_count,
        "gender_ratio": {"male": male_ratio, "female": female_ratio},
        "has_demographic_bias": has_bias,
    }


def check_domain_keyword_bias(
    records: list[dict],
    text_field: str = "text",
) -> dict:
    """도메인 키워드 편향을 탐지한다.

    특정 도메인 키워드가 과도하게 많이 등장하면 도메인 편향 가능성 있다.

    Returns:
        {
            "domain_counts": {"정치": 50, "경제": 300, "사회": 100, ...},
            "dominant_domain": "경제",
            "dominant_ratio": 0.6,
            "has_domain_bias": bool,
        }
    """
    # 도메인별 키워드 (한국어/영어)
    domain_keywords = {
        "정치": ["정치", "대통령", "국회", "정부", "선거", "정당", "politics", "government", "election", "president"],
        "경제": ["경제", "주식", "금융", "기업", "시장", "투자", "경제", "economy", "stock", "finance", "market", "investment", "company"],
        "사회": ["사회", "범죄", "교육", "복지", "노동", "환경", "사회문제", "society", "crime", "education", "welfare", "labor"],
        "기술": ["기술", "인공지능", "소프트웨어", "하드웨어", "인터넷", "computer", "ai", "software", "hardware", "internet", "technology"],
        "문화": ["문화", "예술", "영화", "음악", "책", "문학", "문화예술", "culture", "art", "movie", "music", "book", "literature"],
        "스포츠": ["스포츠", "축구", "야구", "농구", "운동", "경기", "sports", "soccer", "baseball", "basketball", "exercise"],
    }

    domain_counts: dict[str, int] = dict.fromkeys(domain_keywords, 0)

    for rec in records:
        text = _extract_text(rec, text_field).lower()
        for domain, keywords in domain_keywords.items():
            for kw in keywords:
                if kw in text:
                    domain_counts[domain] += 1
                    break  # 한 도메인당 한 문서 한 번만

    total_domain_docs = sum(domain_counts.values())
    if total_domain_docs > 0:
        dominant_domain = max(domain_counts, key=lambda k: domain_counts[k])
        dominant_ratio = round(domain_counts[dominant_domain] / total_domain_docs, 4)
    else:
        dominant_domain = "없음"
        dominant_ratio = 0.0

    # 특정 도메인이 50% 이상이면 도메인 편향으로 판단
    has_bias = dominant_ratio > 0.5

    return {
        "domain_counts": domain_counts,
        "dominant_domain": dominant_domain,
        "dominant_ratio": dominant_ratio,
        "has_domain_bias": has_bias,
    }


# ---------------------------------------------------------------------------
# 통합 편향 검증
# ---------------------------------------------------------------------------


def run_bias_representation_check(
    data_path: Path,
    language: str | None = None,
    label_field: str = "label",
    text_field: str = "text",
    records: list[dict] | None = None,
) -> dict:
    """단일 데이터 파일에 대한 대표성·편향 검증을 실행한다.

    records가 주어지면 파일 로드를 건너뛰고 해당 레코드를 사용한다.

    Returns:
        전체 검증 결과 딕셔너리
    """
    if records is not None:
        _records = records
    else:
        _records = _load_jsonl(data_path)

    result: dict = {
        "data_path": str(data_path),
        "language": language,
        "total_records": len(_records),
        "text_field": text_field,
        "label_field": label_field,
    }

    # 1. 라벨 분포 편향
    result["label_bias"] = check_label_distribution_bias(_records, label_field=label_field, text_field=text_field)

    # 2. 텍스트 길이 편향
    result["length_bias"] = check_text_length_bias(_records, text_field=text_field)

    # 3. 인구통계학적 편향 (성별 키워드)
    result["demographic_bias"] = check_demographic_keyword_bias(_records, text_field=text_field)

    # 4. 도메인 편향
    result["domain_bias"] = check_domain_keyword_bias(_records, text_field=text_field)

    # 종합 판단
    has_issues = (
        result["label_bias"]["has_label_bias"]
        or result["length_bias"]["has_length_bias"]
        or result["demographic_bias"]["has_demographic_bias"]
        or result["domain_bias"]["has_domain_bias"]
    )
    result["has_bias_issues"] = has_issues

    return result


def run_multi_language_bias_check(
    data_dir: Path,
    label_field: str = "label",
    text_field: str = "text",
) -> dict:
    """여러 언어 데이터 디렉토리에 대한 대표성·편향 검증을 실행한다.

    Returns:
        전체 검증 결과 딕셔너리
    """
    lang_records: dict[str, list[dict]] = {}
    lang_results: dict[str, dict] = {}

    # 언어별 파일 패턴: {lang}_annotated.jsonl, {lang}_clean.jsonl 등
    jsonl_files = sorted(data_dir.glob("*.jsonl"))

    for file_path in jsonl_files:
        # 파일명에서 언어 코드 추출 (예: ko_annotated.jsonl → ko)
        stem = file_path.stem
        lang = stem.split("_")[0] if "_" in stem else stem

        if lang not in lang_records:
            lang_records[lang] = []
        lang_records[lang].extend(_load_jsonl(file_path))

    # 각 언어별 편향 검증
    for lang, lang_recs in lang_records.items():
        lang_results[lang] = run_bias_representation_check(
            Path(""),  # data_path는 다중 언어이므로 비움
            language=lang,
            label_field=label_field,
            text_field=text_field,
            records=lang_recs,  # 이미 로드된 레코드 전달
        )

    # 1. 언어별 대표성 (샘플 수 불균형)
    representation = check_language_representation(lang_records, text_field=text_field)

    result: dict = {
        "data_dir": str(data_dir),
        "languages": list(lang_records.keys()),
        "representation": representation,
        "language_results": lang_results,
    }

    # 종합 판단
    any_bias = any(r.get("has_bias_issues", False) for r in lang_results.values())
    result["has_bias_issues"] = representation["has_representation_issue"] or any_bias

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="대표성·편향 탐지 (언어별 샘플 수, 라벨 분포, 텍스트 길이, 인구통계학, 도메인)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="단일 데이터 JSONL 파일 경로",
    )
    parser.add_argument(
        "--multi-lang",
        type=str,
        default=None,
        help="다중 언어 데이터 디렉토리 경로 (예: data/annotated/)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="언어 코드 (단일 데이터 분석 시)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="bias_representation_report.json",
        help="검증 결과 출력 JSON 파일 경로",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="텍스트 필드 이름 (기본: text)",
    )
    parser.add_argument(
        "--label-field",
        type=str,
        default="label",
        help="라벨 필드 이름 (기본: label)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.multi_lang:
        data_dir = Path(args.multi_lang)
        if not data_dir.exists():
            print(f"오류: 다중 언어 데이터 디렉토리가 존재하지 않습니다: {data_dir}", file=sys.stderr)
            return 1
        result = run_multi_language_bias_check(
            data_dir=data_dir,
            label_field=args.label_field,
            text_field=args.text_field,
        )
    elif args.data:
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"오류: 데이터 파일이 존재하지 않습니다: {data_path}", file=sys.stderr)
            return 1
        result = run_bias_representation_check(
            data_path=data_path,
            language=args.language,
            label_field=args.label_field,
            text_field=args.text_field,
        )
    else:
        print("오류: --data 또는 --multi-lang 중 하나는 지정해야 합니다.", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 60)
    print("대표성·편향 검증 결과")
    print("=" * 60)
    print(f"편향 문제 탐지: {'예' if result.get('has_bias_issues', False) else '아니오'}")

    if "representation" in result:
        rep = result["representation"]
        print(f"  - 언어별 대표성 불균형: {'있음' if rep['has_representation_issue'] else '없음'} (불균형 비율: {rep['imbalance_ratio']})")
        print(f"  - 언어별 샘플 수: {rep['language_counts']}")

    if "label_bias" in result:
        lb = result["label_bias"]
        print(f"  - 라벨 분포 편향: {'있음' if lb['has_label_bias'] else '없음'} (최대 비율: {lb['max_ratio']})")

    if "length_bias" in result:
        lnb = result["length_bias"]
        print(f"  - 텍스트 길이 편향: {'있음' if lnb['has_length_bias'] else '없음'} (평균 길이: {lnb['avg_length']})")

    if "demographic_bias" in result:
        db = result["demographic_bias"]
        print(f"  - 인구통계학적 편향: {'있음' if db['has_demographic_bias'] else '없음'} (남성:{db['gender_ratio']['male']}, 여성:{db['gender_ratio']['female']})")

    if "domain_bias" in result:
        dom = result["domain_bias"]
        print(f"  - 도메인 편향: {'있음' if dom['has_domain_bias'] else '없음'} (주도 도메인: {dom['dominant_domain']}, 비율: {dom['dominant_ratio']})")

    print(f"보고서 저장: {output_path}")
    print("=" * 60)

    return 1 if result.get("has_bias_issues", False) else 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "run_bias_representation_check",
    "run_multi_language_bias_check",
    "check_language_representation",
    "check_label_distribution_bias",
    "check_text_length_bias",
    "check_demographic_keyword_bias",
    "check_domain_keyword_bias",
]
