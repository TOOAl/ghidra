"""서브워드 토크나이저 유틸리티 (SentencePiece 기반).

문자 수준 토크나이징의 한계를 극복하기 위해 SentencePiece를 도입한다.
한국어, 중국어, 일본어, 러시아어 등 다언어를 하나의 모델로 통합 처리할 수 있다.

BPE(Byte Pair Encoding) 또는 Unigram 언어 모델링 방식을 사용하여
의미 있는 서브워드 단위로 텍스트를 분할한다.
"""

from __future__ import annotations

import os
from typing import Optional

import sentencepiece as spm


class SentencePieceTokenizer:
    """
    SentencePiece 기반 서브워드 토크나이저.

    모델 파일이 없으면 새로운 모델을 학습할 수 있다.
    기존 MULTILINGUAL_CORPUS의 증강된 텍스트를 학습 데이터로 사용한다.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        vocab_size: int = 1000,
        model_type: str = "bpe",
        character_coverage: float = 0.9995,
        pad_id: int = 0,
        unk_id: int = 1,
        bos_id: int = 2,
        eos_id: int = 3,
    ) -> None:
        """
        Args:
            model_path: 기존 SentencePiece 모델 파일 경로 (None이면 학습 필요)
            vocab_size: 어휘 사전 크기 (새 모델 학습 시 사용)
            model_type: 'bpe' 또는 'unigram'
            character_coverage: 문자 커버리지 비율
            pad_id, unk_id, bos_id, eos_id: 특수 토큰 ID
        """
        self.model_path = model_path
        self._vocab_size = vocab_size
        self.model_type = model_type
        self.character_coverage = character_coverage
        self.pad_id = pad_id
        self.unk_id = unk_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self._sp: Optional[spm.SentencePieceProcessor] = None
        self._vocab: dict[str, int] = {}
        self._id_to_piece: dict[int, str] = {}

        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def load(self, model_path: str) -> None:
        """기존 SentencePiece 모델을 로드한다."""
        self.model_path = model_path
        self._sp = spm.SentencePieceProcessor(model_file=model_path)
        self._build_vocab()

    def _build_vocab(self) -> None:
        """SentencePiece 모델로부터 어휘 사전을 구축한다."""
        if self._sp is None:
            return
        self._vocab = {}
        self._id_to_piece = {}
        for i in range(self._sp.get_piece_size()):
            piece = self._sp.id_to_piece(i)
            self._vocab[piece] = i
            self._id_to_piece[i] = piece

    def train(
        self,
        texts: list[str],
        model_prefix: str,
        vocab_size: int | None = None,
        model_type: str | None = None,
        character_coverage: float | None = None,
    ) -> str:
        """
        텍스트 리스트로부터 SentencePiece 모델을 학습하고 저장한다.

        Args:
            texts: 학습에 사용할 텍스트 리스트
            model_prefix: 저장될 모델 파일 접두사 (예: 'models/spm')
            vocab_size: 어휘 사전 크기
            model_type: 'bpe' 또는 'unigram'
            character_coverage: 문자 커버리지 비율

        Returns:
            저장된 모델 파일 경로
        """
        vocab_size = vocab_size or self._vocab_size
        model_type = model_type or self.model_type
        character_coverage = character_coverage or self.character_coverage

        # 학습용 텍스트를 임시 파일로 저장
        temp_text_path = model_prefix + ".txt"
        with open(temp_text_path, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(text.replace("\n", " ") + "\n")

        # SentencePiece 학습
        spm.SentencePieceTrainer.train(
            input=temp_text_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            pad_id=self.pad_id,
            unk_id=self.unk_id,
            bos_id=self.bos_id,
            eos_id=self.eos_id,
            pad_piece="[PAD]",
            unk_piece="[UNK]",
            bos_piece="[BOS]",
            eos_piece="[EOS]",
            user_defined_symbols=[],
        )

        # 모델 로드
        model_file = model_prefix + ".model"
        self.load(model_file)

        # 임시 텍스트 파일 삭제
        try:
            os.remove(temp_text_path)
        except OSError:
            pass

        return model_file

    def encode(
        self,
        text: str,
        max_len: int = 128,
        add_bos_eos: bool = False,
    ) -> tuple[list[int], list[int]]:
        """
        텍스트를 토큰 ID 시퀀스로 인코딩한다.

        Args:
            text: 입력 텍스트
            max_len: 최대 시퀀스 길이 (패딩/절단)
            add_bos_eos: BOS/EOS 토큰 추가 여부

        Returns:
            input_ids: 토큰 ID 리스트
            attention_mask: 어텐션 마스크 (1=실제 토큰, 0=패딩)
        """
        if self._sp is None:
            raise ValueError("토크나이저 모델이 로드되지 않았습니다. load() 또는 train()을 호출하세요.")

        pieces = self._sp.encode(text, out_type=str)
        ids = [self._sp.piece_to_id(p) for p in pieces]

        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]

        # 절단 또는 패딩
        if len(ids) > max_len:
            ids = ids[:max_len]
        attention_mask = [1] * len(ids)

        while len(ids) < max_len:
            ids.append(self.pad_id)
            attention_mask.append(0)

        return ids, attention_mask

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """토큰 ID 시퀀스를 텍스트로 디코딩한다."""
        if self._sp is None:
            raise ValueError("토크나이저 모델이 로드되지 않았습니다.")

        if skip_special_tokens:
            ids = [
                i
                for i in ids
                if i not in (self.pad_id, self.bos_id, self.eos_id, self.unk_id)
            ]

        pieces = [self._id_to_piece.get(i, "[UNK]") for i in ids]
        return self._sp.decode(pieces)

    @property
    def vocab_size(self) -> int:
        """어휘 사전 크기를 반환한다."""
        if self._sp is not None:
            return self._sp.get_piece_size()
        return self._vocab_size

    @property
    def pad_token_id(self) -> int:
        """PAD 토큰 ID를 반환한다."""
        return self.pad_id

    def get_piece(self, id_: int) -> str:
        """ID에 해당하는 서브워드 조각을 반환한다."""
        if self._sp is not None:
            return self._sp.id_to_piece(id_)
        return self._id_to_piece.get(id_, "[UNK]")


def build_sentencepiece_tokenizer(
    texts: list[str],
    model_prefix: str = "models/spm",
    vocab_size: int = 1000,
    model_type: str = "bpe",
) -> SentencePieceTokenizer:
    """
    텍스트 리스트로부터 SentencePiece 토크나이저를 학습하고 반환한다.

    Args:
        texts: 학습에 사용할 텍스트 리스트
        model_prefix: 모델 파일 저장 경로 접두사
        vocab_size: 어휘 사전 크기
        model_type: 'bpe' 또는 'unigram'

    Returns:
        학습된 SentencePieceTokenizer 인스턴스
    """
    tokenizer = SentencePieceTokenizer(
        vocab_size=vocab_size,
        model_type=model_type,
    )
    tokenizer.train(texts, model_prefix, vocab_size=vocab_size, model_type=model_type)
    return tokenizer
