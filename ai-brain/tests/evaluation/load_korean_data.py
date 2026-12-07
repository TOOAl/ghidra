"""
한국어 평가 데이터셋 로더

KorSTS, KorNLI, KLUE NER, KLUE STS TSV/JSON 파일을
BenchmarkHarness가 사용할 수 있는 딕셔너리 리스트로 변환한다.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional


def load_korsts_tsv(path: Path | str, limit: Optional[int] = None) -> list[dict]:
    """
    KorSTS TSV 파일을 로드한다.
    컬럼: genre, filename, year, id, score, sentence1, sentence2
    """
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append(
                {
                    "sentence_a": row["sentence1"],
                    "sentence_b": row["sentence2"],
                    "score": float(row["score"]),
                }
            )
            if limit and len(samples) >= limit:
                break
    return samples


def load_kornli_tsv(path: Path | str, limit: Optional[int] = None) -> list[dict]:
    """
    KorNLI / XNLI-KO TSV 파일을 로드한다.
    컬럼: sentence1, sentence2, gold_label
    """
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append(
                {
                    "premise": row["sentence1"],
                    "hypothesis": row["sentence2"],
                    "label": row["gold_label"],
                }
            )
            if limit and len(samples) >= limit:
                break
    return samples


def load_klue_sts_json(path: Path | str, limit: Optional[int] = None) -> list[dict]:
    """
    KLUE STS JSON 파일을 로드한다.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = []
    for item in data:
        samples.append(
            {
                "sentence_a": item["sentence1"],
                "sentence_b": item["sentence2"],
                "score": float(item["labels"]["label"]),
            }
        )
        if limit and len(samples) >= limit:
            break
    return samples


def load_klue_ner_tsv(path: Path | str, limit: Optional[int] = None) -> list[dict]:
    """
    KLUE NER TSV (CoNLL 형식) 파일을 로드한다.
    각 문장은 빈 줄로 구분되며, 각 토큰은 CHAR\\tNE_TAG 형식이다.
    """
    samples = []
    current_tokens = []
    current_tags = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("##") or line.strip() == "":
                # 문장 종료
                if current_tokens:
                    text = "".join(current_tokens)
                    entities = _extract_entities(current_tokens, current_tags)
                    samples.append(
                        {
                            "text": text,
                            "entities": entities,
                        }
                    )
                    current_tokens = []
                    current_tags = []
                    if limit and len(samples) >= limit:
                        break
                continue

            parts = line.split("\t")
            if len(parts) >= 2:
                char, tag = parts[0], parts[1]
                current_tokens.append(char)
                current_tags.append(tag)

        # 마지막 문장 처리
        if current_tokens and not (limit and len(samples) >= limit):
            text = "".join(current_tokens)
            entities = _extract_entities(current_tokens, current_tags)
            samples.append(
                {
                    "text": text,
                    "entities": entities,
                }
            )

    return samples


def _extract_entities(tokens: list[str], tags: list[str]) -> list[tuple]:
    """
    BIO 태깅에서 (start, end, type) 엔티티를 추출한다.
    """
    entities = []
    current_entity = None
    current_start = 0
    current_text = ""

    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag == "O" or tag == "":
            if current_entity is not None:
                entities.append((current_start, i, current_entity, current_text))
                current_entity = None
                current_text = ""
            continue

        if tag.startswith("B-"):
            if current_entity is not None:
                entities.append((current_start, i, current_entity, current_text))
            current_entity = tag[2:]
            current_start = i
            current_text = token
        elif tag.startswith("I-"):
            if current_entity is not None:
                current_text += token
            else:
                # I- without B-: treat as B-
                current_entity = tag[2:]
                current_start = i
                current_text = token

    if current_entity is not None:
        entities.append((current_start, len(tokens), current_entity, current_text))

    # (텍스트, 타입) 형태로 반환
    return [(text, etype) for start, end, etype, text in entities]


if __name__ == "__main__":
    from pathlib import Path

    data_dir = Path("ai-brain/data/evaluation")

    # KorSTS
    sts = load_korsts_tsv(data_dir / "korsts_dev.tsv", limit=200)
    print(f"KorSTS: {len(sts)}개 샘플")
    print(f"  예: {sts[0]}")

    # KorNLI
    nli = load_kornli_tsv(data_dir / "kornli_dev.tsv", limit=200)
    print(f"KorNLI: {len(nli)}개 샘플")
    print(f"  예: {nli[0]}")

    # KLUE STS
    klue_sts = load_klue_sts_json(data_dir / "klue_sts_dev.json", limit=200)
    print(f"KLUE STS: {len(klue_sts)}개 샘플")
    print(f"  예: {klue_sts[0]}")

    # KLUE NER
    klue_ner = load_klue_ner_tsv(data_dir / "klue_ner_dev.tsv", limit=200)
    print(f"KLUE NER: {len(klue_ner)}개 샘플")
    print(f"  예: {klue_ner[0]}")
