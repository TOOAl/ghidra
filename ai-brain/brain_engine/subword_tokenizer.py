"""
서브워드 토크나이저 (Subword Tokenizer)

순수 Python 구현, BPE(Byte Pair Encoding) 기반.
외부 라이브러리 의존 없이 자체 구현.

실행 방법:
    python subword_tokenizer.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional


class SubwordTokenizer:
    """
    BPE 기반 서브워드 토크나이저.

    문자 레벨에서 시작하여 가장 자주 등장하는 인접 쌍을 병합하여
    서브워드 단위를 학습합니다.
    """

    def __init__(self, vocab_size: int = 3000) -> None:
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.inv_vocab: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3,
        }

    def _get_stats(self, splits: list[list[str]]) -> Counter:
        """인접 쌍 빈도수를 계산합니다."""
        pairs = Counter()
        for word in splits:
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += 1
        return pairs

    def _merge_pair(
        self, splits: list[list[str]], pair: tuple[str, str]
    ) -> list[list[str]]:
        """특정 인접 쌍을 병합합니다."""
        first, second = pair
        new_splits = []
        for word in splits:
            i = 0
            new_word = []
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_splits.append(new_word)
        return new_splits

    def train(self, texts: list[str]) -> None:
        """
        텍스트 리스트로 BPE 병합 규칙을 학습합니다.

        Args:
            texts: 학습용 텍스트 리스트
        """
        # 특수 토큰 등록
        self.vocab = dict(self.special_tokens)
        current_idx = len(self.special_tokens)

        # 모든 텍스트를 문자 단위로 분할
        splits = [list(text) for text in texts]

        # 문자 빈도수로 어휘 초기화
        char_counter = Counter()
        for text in texts:
            for ch in text:
                char_counter[ch] += 1

        for ch, _ in char_counter.most_common():
            if ch not in self.vocab:
                self.vocab[ch] = current_idx
                current_idx += 1

        # BPE 병합 반복
        while len(self.vocab) < self.vocab_size:
            pairs = self._get_stats(splits)
            if not pairs:
                break

            best_pair = pairs.most_common(1)[0][0]
            if pairs[best_pair] < 2:
                break

            self.merges.append(best_pair)
            merged_token = best_pair[0] + best_pair[1]
            self.vocab[merged_token] = current_idx
            current_idx += 1

            splits = self._merge_pair(splits, best_pair)

        # 역방향 어휘 구성
        self.inv_vocab = {idx: token for token, idx in self.vocab.items()}

        print(f"토크나이저 학습 완료: 어휘 크기={len(self.vocab)}, 병합 규칙={len(self.merges)}개")

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        """
        텍스트를 토큰 ID 시퀀스로 인코딩합니다.

        Args:
            text: 인코딩할 텍스트
            add_special: BOS/EOS 토큰 추가 여부

        Returns:
            토큰 ID 리스트
        """
        ids, _ = self.encode_with_offsets(text, add_special=add_special)
        return ids

    def encode_with_offsets(
        self, text: str, add_special: bool = True
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """
        텍스트를 토큰 ID 시퀀스와 문자 오프셋으로 인코딩합니다.

        각 토큰이 원본 텍스트의 어떤 문자 범위를覆盖하는지 추적하여,
        서브워드 분할로 인한 문자-토큰 위치 불일치를 근본적으로 해결합니다.

        Args:
            text: 인코딩할 텍스트
            add_special: BOS/EOS 토큰 추가 여부

        Returns:
            (토큰 ID 리스트, [(start_char, end_char), ...] 오프셋 리스트)
            special 토큰의 오프셋은 (-1, -1)로 표기
        """
        # BPE 병합 규칙 적용 (문자 단위 분할 유지)
        # 각 문자의 원래 문자 인덱스를 함께 추적
        char_splits = [[(ch, i, i + 1) for i, ch in enumerate(text)]]

        for first, second in self.merges:
            new_split = []
            for word in char_splits:
                i = 0
                new_word = []
                while i < len(word):
                    if (
                        i < len(word) - 1
                        and word[i][0] == first
                        and word[i + 1][0] == second
                    ):
                        # 두 문자를 병합: 새 토큰의 오프셋은 첫 번째 문자의 시작부터 두 번째 문자의 끝까지
                        merged_char = first + second
                        start_char = word[i][1]
                        end_char = word[i + 1][2]
                        new_word.append((merged_char, start_char, end_char))
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_split.append(new_word)
            char_splits = new_split

        # 단일 텍스트이므로 char_splits[0] 사용
        char_tokens = char_splits[0] if char_splits else []

        # 토큰 ID와 오프셋 추출
        ids = []
        offsets = []
        for token_str, start_char, end_char in char_tokens:
            ids.append(self.vocab.get(token_str, self.vocab["<UNK>"]))
            offsets.append((start_char, end_char))

        if add_special:
            bos_id = self.vocab["<BOS>"]
            eos_id = self.vocab["<EOS>"]
            ids = [bos_id] + ids + [eos_id]
            offsets = [(-1, -1)] + offsets + [(-1, -1)]

        return ids, offsets

    def char_to_token_offset(self, char_idx: int, offsets: list[tuple[int, int]]) -> int:
        """
        문자 인덱스를 해당하는 토큰 인덱스로 변환합니다.

        Args:
            char_idx: 원본 텍스트의 문자 인덱스
            offsets: encode_with_offsets()에서 반환한 오프셋 리스트

        Returns:
            해당하는 토큰 인덱스, 없으면 -1
        """
        for token_idx, (start, end) in enumerate(offsets):
            if start <= char_idx < end:
                return token_idx
        return -1

    def decode(self, ids: list[int]) -> str:
        """
        토큰 ID 시퀀스를 텍스트로 디코딩합니다.

        Args:
            ids: 토큰 ID 리스트

        Returns:
            디코딩된 텍스트
        """
        tokens = []
        for idx in ids:
            if idx in (self.vocab["<PAD>"], self.vocab["<BOS>"], self.vocab["<EOS>"]):
                continue
            tokens.append(self.inv_vocab.get(idx, "<UNK>"))
        return "".join(tokens)

    def save(self, path: Path) -> None:
        """토크나이저를 파일로 저장합니다."""
        data = {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"토크나이저 저장: {path} (어휘 {len(self.vocab)}개)")

    @classmethod
    def load(cls, path: Path) -> "SubwordTokenizer":
        """파일에서 토크나이저를 로드합니다."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(vocab_size=data["vocab_size"])
        tokenizer.vocab = data["vocab"]
        tokenizer.merges = [tuple(m) for m in data["merges"]]
        tokenizer.special_tokens = data["special_tokens"]
        tokenizer.inv_vocab = {int(idx): token for token, idx in tokenizer.vocab.items()}
        print(f"토크나이저 로드: {path} (어휘 {len(tokenizer.vocab)}개)")
        return tokenizer


def train_tokenizer_from_data(
    data_dir: Path = Path("ai-brain/data/annotated"),
    vocab_size: int = 3000,
    save_path: Path = Path("ai-brain/models/tokenizer/subword_tokenizer.json"),
) -> SubwordTokenizer:
    """
    주석 데이터에서 토크나이저를 학습하고 저장합니다.

    Returns:
        학습된 SubwordTokenizer
    """
    import json

    texts = []
    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = data_dir / f"{lang}_high_quality.jsonl"
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        texts.append(obj.get("text", ""))

    print(f"토크나이저 학습 데이터: {len(texts)}개 텍스트")

    tokenizer = SubwordTokenizer(vocab_size=vocab_size)
    tokenizer.train(texts)
    tokenizer.save(save_path)

    return tokenizer


if __name__ == "__main__":
    tokenizer = train_tokenizer_from_data()

    # 테스트
    test_texts = [
        "어제 지민이가 학교에서 숙제를 했어.",
        "Yesterday, Jane Smith took the train to the office.",
        "昨天，小明在学校学习。",
    ]
    for text in test_texts:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        print(f"원본: {text}")
        print(f"  토큰 ID: {ids[:15]}...")
        print(f"  디코딩: {decoded}")
        print()
