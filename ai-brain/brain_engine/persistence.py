"""
영구 저장소 모듈 (Permanent Storage Module)

두뇌의 전체 상태(BrainState, 모델 가중치, KB, 토크나이저)를
외장하드 등 이동식 저장소에 영구적으로 저장하고 로드한다.

순수 Python/PyTorch 구현, Hugging Face 외부 의존 없음.

주요 기능:
  - BrainState JSON 직렬화/역직렬화
  - 모델 가중치 Safetensors 저장/로드
  - 이동식 저장소 자동 감지 (외장하드, USB 등)
  - 포터블 경로 처리 (상대 경로, 마운트 포인트 자동 탐지)
  - 저장소 무결성 검증
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file, save_file

from brain_engine.io_utils import load_model_safetensors, save_model_safetensors
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.state import BrainState
from brain_engine.subword_tokenizer import SubwordTokenizer


class BrainPersistence:
    """
    두뇌 영구 저장소 관리자.

    BrainState(모든 뇌 상태)와 모델 가중치를 디스크에 영구 저장하고,
    어떤 환경에서도 동일한 상태로 복원할 수 있다.

    저장 구조 (루트 디렉토리 기준):
      brain/
        ├── state.json          # BrainState 전체 스냅샷 (JSON)
        ├── model.safetensors   # 모델 텐서 가중치
        ├── model.json          # 모델 사이드카 메타데이터 (설정, extra_state 등)
        ├── tokenizer.json      # 토크나이저 어휘/병합 규칙
        └── manifest.json       # 저장소 매니페스트 (버전, 타임스탬프, 체크섬)
    """

    STORAGE_VERSION = "1.0.0"

    # 이동식 저장소 후보 경로 (외장하드, USB, 네트워크 드라이브 등)
    PORTABLE_ROOT_CANDIDATES = [
        # Linux
        Path("/media"),
        Path("/mnt"),
        Path("/run/media"),
        # macOS
        Path("/Volumes"),
        # Windows
        Path("D:/"),
        Path("E:/"),
        Path("F:/"),
        Path("G:/"),
    ]

    def __init__(
        self,
        root_path: Optional[Path | str] = None,
        auto_detect: bool = True,
    ) -> None:
        """
        BrainPersistence 초기화.

        Args:
            root_path: 저장소 루트 경로 (None이면 auto_detect로 탐색)
            auto_detect: 이동식 저장소 자동 탐지 여부
        """
        self.root_path: Optional[Path] = None
        self.auto_detect = auto_detect

        if root_path is not None:
            self.root_path = Path(root_path)
            self.root_path.mkdir(parents=True, exist_ok=True)
        elif auto_detect:
            self.root_path = self._detect_portable_storage()

        self.brain_dir: Optional[Path] = None
        if self.root_path is not None:
            self.brain_dir = self.root_path / "brain"
            self.brain_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 저장소 탐지 및 경로 관리
    # ------------------------------------------------------------------

    def _detect_portable_storage(self) -> Optional[Path]:
        """
        이동식 저장소를 자동으로 탐지한다.

        우선순위:
          1. 환경 변수 BRAIN_STORAGE_ROOT
          2. /media, /mnt, /Volumes 아래의 마운트 포인트
          3. Windows D:~G: 드라이브
        """
        # 환경 변수 우선
        env_root = os.environ.get("BRAIN_STORAGE_ROOT")
        if env_root:
            p = Path(env_root)
            if p.exists():
                return p

        # 마운트 포인트 탐색
        for candidate in self.PORTABLE_ROOT_CANDIDATES:
            if candidate.exists():
                # 하위 디렉토리 중 마운트된 장치 찾기
                try:
                    for entry in candidate.iterdir():
                        if entry.is_dir() and os.path.ismount(entry):
                            return entry
                except PermissionError:
                    continue
                # 후보 디렉토리 자체 사용
                return candidate

        return None

    def is_available(self) -> bool:
        """저장소를 사용할 수 있는지 반환."""
        return self.root_path is not None and self.root_path.exists()

    def _manifest_path(self) -> Path:
        assert self.brain_dir is not None
        return self.brain_dir / "manifest.json"

    def _state_path(self) -> Path:
        assert self.brain_dir is not None
        return self.brain_dir / "state.json"

    def _tokenizer_path(self) -> Path:
        assert self.brain_dir is not None
        return self.brain_dir / "tokenizer.json"

    # ------------------------------------------------------------------
    # 체크섬 및 무결성
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_checksum(data: bytes) -> str:
        """데이터의 SHA-256 체크섬을 계산."""
        return hashlib.sha256(data).hexdigest()[:16]

    def _write_manifest(
        self,
        files: dict[str, str],
        metadata: Optional[dict] = None,
    ) -> None:
        """저장소 매니페스트를 작성."""
        assert self.brain_dir is not None
        manifest = {
            "version": self.STORAGE_VERSION,
            "created_at": time.time(),
            "files": files,
            "metadata": metadata or {},
        }
        manifest_path = self._manifest_path()
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    def _read_manifest(self) -> Optional[dict]:
        """저장소 매니페스트를 읽는다."""
        manifest_path = self._manifest_path()
        if not manifest_path.exists():
            return None
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def verify_integrity(self) -> dict:
        """
        저장소 무결성을 검증한다.

        Returns:
            검증 결과 딕셔너리 (valid, missing_files, checksum_errors)
        """
        if not self.is_available():
            return {
                "valid": False,
                "error": "저장소를 사용할 수 없음",
            }

        manifest = self._read_manifest()
        if manifest is None:
            return {
                "valid": False,
                "error": "매니페스트를 찾을 수 없음",
            }

        missing = []
        checksum_errors = []

        for filename, expected_checksum in manifest.get("files", {}).items():
            filepath = self.brain_dir / filename
            if not filepath.exists():
                missing.append(filename)
                continue
            data = filepath.read_bytes()
            actual = self._compute_checksum(data)
            if actual != expected_checksum:
                checksum_errors.append(filename)

        return {
            "valid": len(missing) == 0 and len(checksum_errors) == 0,
            "missing_files": missing,
            "checksum_errors": checksum_errors,
            "manifest_version": manifest.get("version"),
        }

    # ------------------------------------------------------------------
    # 저장
    # ------------------------------------------------------------------

    def save(
        self,
        model: HybridRuleNeuralModel,
        tokenizer: Optional[SubwordTokenizer] = None,
        metadata: Optional[dict] = None,
    ) -> dict:
        """
        두뇌 전체 상태를 저장소에 저장한다.

        Args:
            model: HybridRuleNeuralModel 인스턴스
            tokenizer: SubwordTokenizer 인스턴스 (선택)
            metadata: 추가 메타데이터 (선택)

        Returns:
            저장 결과 딕셔너리
        """
        if not self.is_available():
            raise RuntimeError(
                "저장소를 사용할 수 없음. root_path를 설정하거나 이동식 저장소를 연결하세요."
            )

        assert self.brain_dir is not None
        saved_files: dict[str, str] = {}

        # 1. BrainState JSON 저장
        brain_state = model.brain_state.snapshot()
        state_path = self._state_path()
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(brain_state, f, ensure_ascii=False, indent=2)
        saved_files["state.json"] = self._compute_checksum(
            state_path.read_bytes()
        )

        # 2. 모델 가중치 Safetensors 저장
        # save_model_safetensors는 모델 경로를 받음
        model_path = self.brain_dir / "model"
        save_model_safetensors(
            model=model,
            config=model.config,
            model_path=model_path,
        )
        safetensors_path = self.brain_dir / "model.safetensors"
        model_json_path = self.brain_dir / "model.json"
        if safetensors_path.exists():
            saved_files["model.safetensors"] = self._compute_checksum(
                safetensors_path.read_bytes()
            )
        if model_json_path.exists():
            saved_files["model.json"] = self._compute_checksum(
                model_json_path.read_bytes()
            )

        # 3. 토크나이저 저장
        if tokenizer is None:
            tokenizer = model.rule_generalizer.tokenizer
        if tokenizer is None:
            # 토크나이저가 없으면 기본 토크나이저 생성 (상태 손실 방지)
            tokenizer = SubwordTokenizer(vocab_size=model.config.vocab_size)
            tokenizer.vocab.update(tokenizer.special_tokens)
            tokenizer.inv_vocab.update(
                {v: k for k, v in tokenizer.special_tokens.items()}
            )
        if tokenizer is not None:
            tok_data = {
                "vocab_size": tokenizer.vocab_size,
                "vocab": tokenizer.vocab,
                "inv_vocab": {
                    str(k): v for k, v in tokenizer.inv_vocab.items()
                },
                "merges": tokenizer.merges,
                "special_tokens": tokenizer.special_tokens,
            }
            tok_path = self._tokenizer_path()
            with open(tok_path, "w", encoding="utf-8") as f:
                json.dump(tok_data, f, ensure_ascii=False, indent=2)
            saved_files["tokenizer.json"] = self._compute_checksum(
                tok_path.read_bytes()
            )

        # 4. 설정 파일 저장 (포터블 두뇌를 위해 설정도 함께 저장)
        config_path = self.brain_dir / "config.json"
        if hasattr(model, "config_loader") and model.config_loader is not None:
            config_data = model.config_loader._config
        else:
            config_data = {}
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)
        saved_files["config.json"] = self._compute_checksum(
            config_path.read_bytes()
        )

        # 5. 매니페스트 작성
        self._write_manifest(
            files=saved_files,
            metadata={
                "model_config": {
                    "vocab_size": model.config.vocab_size,
                    "d_model": model.config.d_model,
                    "n_heads": model.config.n_heads,
                    "n_layers": model.config.n_layers,
                    "d_ff": model.config.d_ff,
                    "max_len": model.config.max_len,
                },
                "saved_at": time.time(),
                **(metadata or {}),
            },
        )

        return {
            "saved": True,
            "root_path": str(self.root_path),
            "brain_dir": str(self.brain_dir),
            "files": saved_files,
            "manifest": str(self._manifest_path()),
        }

    # ------------------------------------------------------------------
    # 로드
    # ------------------------------------------------------------------

    def load(
        self,
        model: Optional[HybridRuleNeuralModel] = None,
        tokenizer: Optional[SubwordTokenizer] = None,
        device: str = "cpu",
    ) -> tuple[HybridRuleNeuralModel, Optional[SubwordTokenizer]]:
        """
        저장소에서 두뇌 전체 상태를 로드한다.

        Args:
            model: 기존 모델 인스턴스 (None이면 새로 생성)
            tokenizer: 기존 토크나이저 (None이면 저장소에서 로드)
            device: 로드할 디바이스

        Returns:
            (모델, 토크나이저) 튜플
        """
        if not self.is_available():
            raise RuntimeError(
                "저장소를 사용할 수 없음. root_path를 설정하거나 이동식 저장소를 연결하세요."
            )

        # 무결성 검증
        integrity = self.verify_integrity()
        if not integrity["valid"]:
            print(f"  경고: 저장소 무결성 검증 실패 - {integrity.get('error', '')}")
            if integrity.get("missing_files"):
                print(f"    누락된 파일: {integrity['missing_files']}")
            if integrity.get("checksum_errors"):
                print(f"    체크섬 오류: {integrity['checksum_errors']}")

        # 1. 모델 로드 (Safetensors + 사이드카 JSON)
        model_path = self.brain_dir / "model"
        if model is None:
            model = load_model_safetensors(
                model_path=model_path,
                tokenizer=tokenizer,
                device=device,
            )
        else:
            # 기존 모델에 가중치만 로드
            safetensors_path = self.brain_dir / "model.safetensors"
            if safetensors_path.exists():
                state_dict = load_file(str(safetensors_path), device=device)
                model.load_state_dict(state_dict, strict=False)
                model = model.to(device)

            # 사이드카에서 extra_state (brain_state) 로드
            model_json_path = self.brain_dir / "model.json"
            if model_json_path.exists():
                with open(model_json_path, "r", encoding="utf-8") as f:
                    sidecar = json.load(f)
                extra_state = sidecar.get("extra_state", None)
                if extra_state is not None:
                    model.load_extra_state(extra_state)

        # 2. 토크나이저 로드
        if tokenizer is None:
            tok_path = self._tokenizer_path()
            if tok_path.exists():
                with open(tok_path, "r", encoding="utf-8") as f:
                    tok_data = json.load(f)
                tokenizer = SubwordTokenizer(
                    vocab_size=tok_data.get("vocab_size", 3000),
                )
                tokenizer.vocab = tok_data.get("vocab", {})
                tokenizer.inv_vocab = {
                    int(k): v for k, v in tok_data.get("inv_vocab", {}).items()
                }
                tokenizer.merges = tok_data.get("merges", [])
                tokenizer.special_tokens = tok_data.get("special_tokens", {})
            else:
                tokenizer = SubwordTokenizer(vocab_size=1000)

        model.rule_generalizer.tokenizer = tokenizer
        if model.kb_manager:
            model.kb_manager.tokenizer = tokenizer

        # 4. 설정 파일 로드 (포터블 두뇌를 위해 설정도 함께 복원)
        config_json_path = self.brain_dir / "config.json"
        if config_json_path.exists():
            with open(config_json_path, "r", encoding="utf-8") as f:
                saved_config = json.load(f)
            # 저장된 설정을 모델의 config_loader에 적용
            if hasattr(model, "config_loader") and model.config_loader is not None:
                model.config_loader._config = saved_config
                model.config_loader._get_cache.clear()

        # 3. BrainState는 load_extra_state에서 이미 복원됨
        # (model.load_extra_state가 brain_state.restore를 호출함)

        return model, tokenizer

    # ------------------------------------------------------------------
    # 편의 메서드
    # ------------------------------------------------------------------

    def get_info(self) -> dict:
        """저장소 정보를 반환."""
        if not self.is_available():
            return {
                "available": False,
                "reason": "저장소를 사용할 수 없음",
            }

        manifest = self._read_manifest()
        integrity = self.verify_integrity()

        return {
            "available": True,
            "root_path": str(self.root_path),
            "brain_dir": str(self.brain_dir),
            "version": manifest.get("version") if manifest else None,
            "created_at": manifest.get("created_at") if manifest else None,
            "integrity": integrity,
            "files": list((manifest.get("files", {}).keys()) if manifest else []),
        }


# ---------------------------------------------------------------------------
# 전역 영구 저장소 인스턴스 (편의 함수용)
# ---------------------------------------------------------------------------

_global_persistence: Optional[BrainPersistence] = None


def get_global_persistence(
    root_path: Optional[Path | str] = None,
    auto_detect: bool = True,
) -> BrainPersistence:
    """
    전역 영구 저장소 인스턴스를 반환 (싱글톤).

    Args:
        root_path: 저장소 루트 경로
        auto_detect: 이동식 저장소 자동 탐지 여부

    Returns:
        BrainPersistence 인스턴스
    """
    global _global_persistence
    if _global_persistence is None:
        _global_persistence = BrainPersistence(
            root_path=root_path,
            auto_detect=auto_detect,
        )
    return _global_persistence


def save_brain(
    model: HybridRuleNeuralModel,
    tokenizer: Optional[SubwordTokenizer] = None,
    root_path: Optional[Path | str] = None,
    metadata: Optional[dict] = None,
) -> dict:
    """
    두뇌 상태를 저장소에 저장한다 (편의 함수).

    Args:
        model: HybridRuleNeuralModel 인스턴스
        tokenizer: SubwordTokenizer 인스턴스
        root_path: 저장소 루트 경로
        metadata: 추가 메타데이터

    Returns:
        저장 결과 딕셔너리
    """
    persistence = get_global_persistence(root_path=root_path)
    return persistence.save(model=model, tokenizer=tokenizer, metadata=metadata)


def load_brain(
    model: Optional[HybridRuleNeuralModel] = None,
    tokenizer: Optional[SubwordTokenizer] = None,
    root_path: Optional[Path | str] = None,
    device: str = "cpu",
) -> tuple[HybridRuleNeuralModel, Optional[SubwordTokenizer]]:
    """
    저장소에서 두뇌 상태를 로드한다 (편의 함수).

    Args:
        model: 기존 모델 인스턴스
        tokenizer: 기존 토크나이저
        root_path: 저장소 루트 경로
        device: 로드할 디바이스

    Returns:
        (모델, 토크나이저) 튜플
    """
    persistence = get_global_persistence(root_path=root_path)
    return persistence.load(model=model, tokenizer=tokenizer, device=device)