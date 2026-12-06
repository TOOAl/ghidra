#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국어 서브워드 토크나이저 (BPE 기반)

현재 문자 기반 토크나이저를 대체하여,
서브워드 단위로 토큰화함으로써 모델의 표현력을 향상시킨다.

주요 기능:
  - BPE (Byte Pair Encoding) 기반 서브워드 학습
  - 한국어 한글 음절을 초성/중성/종성으로 분해 option
  - 인코더/디코더 지원
  - vocab 파일 저장/로드
  - 특수 토큰 (<pad>, _UNK_, <bos>, <eos>, <mask>) 지원

사용 예:
    tokenizer = KoreanSubwordTokenizer(vocab_size=8000)
    tokenizer.train(texts)
    ids = tokenizer.encode("오늘 날씨가 좋다")
    text = tokenizer.decode(ids)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional


# 특수 토큰
SPECIAL_TOKENS = ["<pad>", "UNK", "<bos>", "<eos>", "<mask>"]


def _get_special_tokens() -> list[str]:
    return ["<pad>", "UNK", "<bos>", "<eos>", "<mask>"]


def _decompose_hangul(char: str) -> str:
    """한글 음절을 초성/중성/종성으로 분해하여 반환한다."""
    code = ord(char)
    if not (0xAC00 <= code <= 0xD7AF):
        return char

    base = code - 0xAC00
    cho = base // 588  # 21 * 28
    jung = (base % 588) // 28
    jong = base % 28

    CHO_LIST = [
        "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ", "ㅆ",
        "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    ]
    JUNG_LIST = [
        "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ",
        "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
    ]
    JONG_LIST = [
        "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ",
        "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ",
        "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    ]

    result = CHO_LIST[cho] + JUNG_LIST[jung]
    if jong > 0:
        result += JONG_LIST[jong]
    return result


def _get_stats(vocab: dict) -> Counter:
    """인접 심볼 쌍의 빈도를 계산한다."""
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


def _merge_vocab(pair: tuple, vocab: dict) -> dict:
    """주어진 쌍을 병합한 새 vocab을 반환한다."""
    new_vocab = {}
    bigram = " ".join(pair)
    replacement = "".join(pair)
    pattern = re.compile(r"(?<!\S)" + re.escape(bigram) + r"(?!\S)")
    for word, freq in vocab.items():
        new_word = pattern.sub(replacement, " ".join(word))
        new_vocab[tuple(new_word.split())] = freq
    return new_vocab


class KoreanSubwordTokenizer:
    """
    BPE 기반 한국어 서브워드 토크나이저.

    Args:
        vocab_size: 최종 어휘 크기 (특수 토큰 포함)
        decompose_hangul: 한글 음절을 초/중/종성으로 분해할지 여부
        lowercase: 소문자화 여부 (한국어에는 영향 없음)
    """

    def __init__(
        self,
        vocab_size: int = 8000,
        decompose_hangul: bool = True,
        lowercase: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.decompose_hangul = decompose_hangul
        self.lowercase = lowercase

        self.token_to_id: dict = {}
        self.id_to_token: dict = {}
        self.merges: list = []
        self._trained = False

        # 특수 토큰 예약
        for i, tok in enumerate(_get_special_tokens()):
            self.token_to_id[tok] = i
            self.id_to_token[i] = tok

    # ------------------------------------------------------------------
    # 사전 처리
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess(text: str, decompose_hangul: bool, lowercase: bool) -> str:
        if lowercase:
            text = text.lower()
        if decompose_hangul:
            parts = []
            for ch in text:
                if 0xAC00 <= ord(ch) <= 0xD7AF:
                    parts.append(_decompose_hangul(ch))
                else:
                    parts.append(ch)
            text = " ".join(parts)
        return text

    # ------------------------------------------------------------------
    # 학습
    # ------------------------------------------------------------------

    def train(self, texts: list, min_freq: int = 2) -> None:
        """
        BPE 병합 규칙을 학습한다.

        Args:
            texts: 학습용 텍스트 리스트
            min_freq: 최소 빈도 (이하 빈도의 병합은 제외)
        """
        vocab = Counter()
        for text in texts:
            processed = self._preprocess(text, self.decompose_hangul, self.lowercase)
            for word in processed.split():
                if word:
                    vocab[tuple(word)] += 1

        n_special = len(_get_special_tokens())
        target_merges = self.vocab_size - n_special

        while len(self.merges) < target_merges and vocab:
            pairs = _get_stats(vocab)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            if pairs[best_pair] < min_freq:
                break

            self.merges.append(best_pair)
            vocab = _merge_vocab(best_pair, vocab)

        # 최종 어휘 구축
        self.token_to_id = {tok: i for i, tok in enumerate(_get_special_tokens())}
        self.id_to_token = {i: tok for i, tok in enumerate(_get_special_tokens())}

        current_id = n_special
        for word_tuple, freq in vocab.items():
            for token in word_tuple:
                if token not in self.token_to_id:
                    self.token_to_id[token] = current_id
                    self.id_to_token[current_id] = token
                    current_id += 1
                    if current_id >= self.vocab_size:
                        break
            if current_id >= self.vocab_size:
                break

        self._trained = True

    # ------------------------------------------------------------------
    # 인코딩 / 디코딩
    # ------------------------------------------------------------------

    def _apply_bpe(self, word: str) -> list:
        """단어에 학습된 BPE 병합 규칙을 적용한다."""
        if not self._trained:
            return list(word)

        symbols = list(word)
        if len(symbols) == 1:
            return symbols

        while True:
            pairs = []
            for i in range(len(symbols) - 1):
                pairs.append((symbols[i], symbols[i + 1]))

            best_pair = None
            best_rank = len(self.merges)
            for pair in pairs:
                if pair in self.merges:
                    rank = self.merges.index(pair)
                    if rank < best_rank:
                        best_rank = rank
                        best_pair = pair

            if best_pair is None:
                break

            new_symbols = []
            i = 0
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and (symbols[i], symbols[i + 1]) == best_pair
                ):
                    new_symbols.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

            if len(symbols) == 1:
                break

        return symbols

    def encode(
        self,
        text: str,
        add_special: bool = True,
        max_len: Optional[int] = None,
    ) -> list:
        """
        텍스트를 토큰 ID 리스트로 변환한다.

        Args:
            text: 입력 텍스트
            add_special: <bos>, <eos> 추가 여부
            max_len: 최대 길이 (초과 시 자름, 부족 시 패딩)
        """
        if not self._trained:
            raise RuntimeError(
                "토크나이저가 학습되지 않았습니다. train()을 먼저 호출하세요."
            )

        processed = self._preprocess(text, self.decompose_hangul, self.lowercase)
        words = processed.split()

        ids: list = []
        if add_special:
            ids.append(self.token_to_id["<bos>"])

        for word in words:
            subwords = self._apply_bpe(word)
            for sw in subwords:
                ids.append(self.token_to_id.get(sw, self.token_to_id["UNK"]))

        if add_special:
            ids.append(self.token_to_id["<eos>"])

        if max_len is not None:
            if len(ids) > max_len:
                ids = ids[: max_len - 1] + [self.token_to_id["<eos>"]]
            else:
                ids = ids + [self.token_to_id["<pad>"]] * (max_len - len(ids))

        return ids

    def decode(self, ids: list, skip_special: bool = True) -> str:
        """토큰 ID 리스트를 텍스트로 변환한다."""
        tokens = []
        for idx in ids:
            token = self.id_to_token.get(idx, "UNK")
            if skip_special and token in _get_special_tokens():
                continue
            tokens.append(token)

        text = "".join(tokens)

        if self.decompose_hangul:
            text = self._recompose_hangul(text)

        return text

    @staticmethod
    def _recompose_hangul(text: str) -> str:
        """분해된 한글 자모를 음절로 재조합한다."""
        result = []
        i = 0
        CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
        JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
        JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

        while i < len(text):
            ch = text[i]
            if ch in CHO:
                cho_idx = CHO.index(ch)
                if i + 1 < len(text) and text[i + 1] in JUNG:
                    jung_idx = JUNG.index(text[i + 1])
                    jong_idx = 0
                    if i + 2 < len(text) and text[i + 2] in JONG:
                        jong_idx = JONG.index(text[i + 2])
                        i += 3
                    else:
                        i += 2
                    code = 0xAC00 + cho_idx * 588 + jung_idx * 28 + jong_idx
                    result.append(chr(code))
                else:
                    result.append(ch)
                    i += 1
            else:
                result.append(ch)
                i += 1

        return "".join(result)

    # ------------------------------------------------------------------
    # 저장 / 로드
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """토크나이저 상태를 JSON으로 저장한다."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "decompose_hangul": self.decompose_hangul,
            "lowercase": self.lowercase,
            "token_to_id": self.token_to_id,
            "merges": [[a, b] for a, b in self.merges],
            "_trained": self._trained,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> "KoreanSubwordTokenizer":
        """JSON에서 토크나이저를 로드한다."""
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(
            vocab_size=data["vocab_size"],
            decompose_hangul=data.get("decompose_hangul", True),
            lowercase=data.get("lowercase", False),
        )
        tokenizer.token_to_id = data["token_to_id"]
        tokenizer.id_to_token = {int(k): v for k, v in data.get("id_to_token", {}).items()} if "id_to_token" in data else {v: k for k, v in data["token_to_id"].items()}
        tokenizer.merges = [tuple(m) for m in data.get("merges", [])]
        tokenizer._trained = data.get("_trained", True)
        return tokenizer

    def get_vocab_size(self) -> int:
        return len(self.token_to_id)


__all__ = ["KoreanSubwordTokenizer", "SPECIAL_TOKENS"]
