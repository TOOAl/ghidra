"""BIO 라벨 생성기 모듈.

BIOLabelGenerator: 텍스트와 값 쌍을 BIO 형식 라벨 시퀀스로 변환.
"""

from __future__ import annotations

from typing import Optional


class BIOLabelGenerator:
    """텍스트와 값 쌍을 BIO 형식 라벨 시퀀스로 변환하는 생성자.

    정확 일치 → 부분 일치 → LCS 정렬 → 문자 수준 폴백 순으로
    값의 위치를 탐지해 BIO 라벨(B=시작, I=이어짐, O=기타)을 생성한다.
    """

    def __init__(self, tokenizer, max_len: int = 128) -> None:
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.stats = {
            "total": 0,
            "exact_match": 0,
            "partial_match": 0,
            "lcs_match": 0,
            "char_fallback": 0,
            "failed": 0,
        }

    def generate(self, text: str, value: Optional[str]) -> list[int]:
        """텍스트와 값을 받아 BIO 라벨 시퀀스를 반환한다."""
        self.stats["total"] += 1
        bio = [0] * self.max_len
        if not value or not isinstance(value, str) or len(value) == 0:
            return bio
        text_ids = self.tokenizer.encode(text, add_special=True)
        if len(text_ids) > self.max_len:
            text_ids = text_ids[: self.max_len]
        while len(text_ids) < self.max_len:
            text_ids.append(0)
        value_ids = self.tokenizer.encode(value, add_special=False)
        if len(value_ids) == 0:
            self.stats["failed"] += 1
            return bio
        bio_start = self._exact_match(text_ids, value_ids)
        if bio_start is not None:
            self._fill_bio(bio, bio_start, len(value_ids))
            self.stats["exact_match"] += 1
            return bio
        bio_start, match_len = self._partial_consecutive_match(text_ids, value_ids)
        if bio_start is not None and match_len >= 1:
            self._fill_bio(bio, bio_start, match_len)
            self.stats["partial_match"] += 1
            return bio
        bio_start = self._lcs_align(text_ids, value_ids, min_ratio=0.30)
        if bio_start is not None:
            lcs_len = self._lcs_length(text_ids, value_ids)
            self._fill_bio(bio, bio_start, max(1, lcs_len))
            self.stats["lcs_match"] += 1
            return bio
        bio_start = self._char_level_fallback(text, value)
        if bio_start is not None and bio_start < self.max_len:
            bio[bio_start] = 1
            self.stats["char_fallback"] += 1
            return bio
        self.stats["failed"] += 1
        return bio

    def _exact_match(self, text_ids: list[int], value_ids: list[int]) -> Optional[int]:
        for start in range(len(text_ids) - len(value_ids) + 1):
            if text_ids[start : start + len(value_ids)] == value_ids:
                return start
        return None

    def _partial_consecutive_match(
        self, text_ids: list[int], value_ids: list[int]
    ) -> tuple[Optional[int], int]:
        first_value_id = value_ids[0]
        best_start = None
        best_len = 0
        for start in range(len(text_ids)):
            if text_ids[start] != first_value_id:
                continue
            match_len = 0
            while (
                start + match_len < len(text_ids)
                and match_len < len(value_ids)
                and text_ids[start + match_len] == value_ids[match_len]
            ):
                match_len += 1
            if match_len > best_len:
                best_len = match_len
                best_start = start
        return (best_start, best_len) if best_start is not None else (None, 0)

    def _lcs_length(self, seq1: list[int], seq2: list[int]) -> int:
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i - 1] == seq2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]

    def _lcs_align(
        self, text_ids: list[int], value_ids: list[int], min_ratio: float = 0.30
    ) -> Optional[int]:
        lcs_len = self._lcs_length(text_ids, value_ids)
        if lcs_len < min_ratio * len(value_ids):
            return None
        m, n = len(text_ids), len(value_ids)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text_ids[i - 1] == value_ids[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        i, j = m, n
        while i > 0 and j > 0:
            if text_ids[i - 1] == value_ids[j - 1]:
                i -= 1
                j -= 1
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        return i if i < self.max_len else None

    def _fill_bio(self, bio: list[int], start: int, length: int) -> None:
        if start < 0 or start >= self.max_len:
            return
        bio[start] = 1
        for k in range(1, min(length, self.max_len - start)):
            bio[start + k] = 2

    def _char_level_fallback(self, text: str, value: str) -> Optional[int]:
        idx = text.find(value)
        if idx == -1:
            return None
        try:
            token_ids, offsets = self.tokenizer.encode_with_offsets(text, add_special=True)
            if len(token_ids) > self.max_len:
                token_ids = token_ids[: self.max_len]
                offsets = offsets[: self.max_len]
            token_idx = self.tokenizer.char_to_token_offset(idx, offsets)
            if token_idx == -1 or token_idx >= self.max_len:
                return None
            return token_idx
        except Exception:
            return None

    def get_stats(self) -> dict:
        total = max(self.stats["total"], 1)
        return {
            "total": self.stats["total"],
            "exact_match": self.stats["exact_match"],
            "exact_match_rate": self.stats["exact_match"] / total,
            "partial_match": self.stats["partial_match"],
            "partial_match_rate": self.stats["partial_match"] / total,
            "lcs_match": self.stats["lcs_match"],
            "lcs_match_rate": self.stats["lcs_match"] / total,
            "char_fallback": self.stats["char_fallback"],
            "char_fallback_rate": self.stats["char_fallback"] / total,
            "failed": self.stats["failed"],
            "failed_rate": self.stats["failed"] / total,
            "success_rate": (
                self.stats["exact_match"]
                + self.stats["partial_match"]
                + self.stats["lcs_match"]
                + self.stats["char_fallback"]
            )
            / total,
        }
