"""
설정 로더 모듈 (Config Loader)

외부 설정 파일(brain_config.json)을 읽고, 모든 모듈이 설정 값에
일관되게 접근할 수 있도록 제공한다.

순수 Python 구현 (json, os, pathlib만 사용). 외부 의존 없음.

주요 기능:
  - JSON 설정 파일 로드 및 캐싱
  - 타입 안전한 설정 접근 (get_int, get_float, get_str, get_list, get_dict)
  - 기본값 fallback (설정 파일에 누락된 키는 기본값 사용)
  - 핫리로드 (파일 변경 시 자동 재로드)
  - 설정 검증 (필수 키 존재 확인)
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .portable_paths import application_root


class ConfigLoader:
    """
    설정 로더.

    뇌 시스템의 모든 설정을 외부 JSON 파일에서 로드한다.
    모듈은 이 로더를 통해 설정 값에 접근하므로, 설정 파일을 수정하기만
    하면 코드 변경 없이 시스템 동작을 변경할 수 있다.

    스레드 안전성을 위해 RLock을 사용한다.
    """

    # 기본 설정값 (설정 파일 누락 시 사용)
    _DEFAULTS: dict[str, Any] = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 8000,
            "d_model": 256,
            "n_heads": 8,
            "n_layers": 6,
            "d_ff": 1024,
            "max_len": 256,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "2.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
            "use_compact_index": False,
            "nli_classes": 3,
        },
        "static_verifier": {
            "enabled": True,
            "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3,
            "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4,
            "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [
                ["장소", "행위자"],
                ["시간", "장소"],
                ["수단", "행위자"],
            ],
            "var_format_patterns": {},
            "negation_patterns": {},
            "hypothesis_patterns": {},
        },
        "extractor": {
            "supported_languages": ["ko", "en", "zh", "ja", "ru"],
            "extraction_variables": [
                "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
            ],
            "default_confidence_tiers": {
                "keyword_with_particle": 0.90,
                "keyword_with_general_particle": 0.85,
                "keyword_single_word_boundary": 0.80,
                "phrase_keyword": 0.92,
                "phrase_keyword_location": 0.95,
                "regex_pattern": 0.75,
            },
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {
                "문제 인식": 0.9,
                "해결 방법 분석": 0.3,
                "프로세스 설계": 0.85,
                "데이터 수집": 0.8,
                "분석": 0.8,
                "모순 분석": 0.7,
                "모순 해결": 1.0,
                "결과 분석": 0.3,
            },
            "meta_confidence_weights": {
                "avg_confidence": 0.35,
                "consistency": 0.25,
                "late_stage_strength": 0.25,
                "monotonicity": 0.15,
            },
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {
                "focus_bonus": 0.05,
                "fatigue_penalty": 0.02,
                "curiosity_bonus": 0.02,
                "stability_bonus": 0.01,
            },
            "inference_failure": {
                "focus_penalty": 0.08,
                "fatigue_penalty": 0.05,
                "curiosity_penalty": 0.02,
                "stability_penalty": 0.03,
            },
            "idle_rest": {
                "fatigue_reduction": 0.15,
                "stability_recovery": 0.1,
                "focus_recovery": 0.05,
            },
            "background_training": {
                "fatigue_increase": 0.03,
                "focus_bonus_per_pattern": 0.01,
                "curiosity_bonus_per_forgotten": 0.005,
            },
            "inference_bonus": {
                "focus_weight": 0.3,
                "focus_center": 0.5,
                "fatigue_weight": 0.4,
                "fatigue_center": 0.3,
                "min": 0.5,
                "max": 1.5,
            },
            "learning_rate_modifier": {
                "fatigue_weight": 0.3,
                "curiosity_weight": 0.2,
                "curiosity_center": 0.5,
                "min": 0.5,
                "max": 1.5,
            },
        },
    }

    # 필수 섹션 (설정 파일에 반드시 있어야 하는 섹션)
    _REQUIRED_SECTIONS = [
        "model",
        "static_verifier",
        "extractor",
        "idle_trainer",
        "curiosity",
        "cognitive_cycle",
        "mood",
    ]

    # 설정 값 검증 스키마 (섹션 -> 키 -> (타입, 최소값, 최대값))
    _VALIDATION_SCHEMA = {
        "model": {
            "vocab_size": (int, 1, None),
            "d_model": (int, 1, None),
            "n_heads": (int, 1, None),
            "n_layers": (int, 1, None),
            "d_ff": (int, 1, None),
            "max_len": (int, 1, None),
            "dropout": (float, 0.0, 1.0),
            "num_vars": (int, 1, None),
            "bio_classes": (int, 1, None),
            "bio_loss_weight": (float, 0.0, None),
            "confidence_head_weight": (float, 0.0, None),
            "cross_calibration_weight": (float, 0.0, None),
            "rule_conf_thresh": (float, 0.0, 1.0),
            "entity_threshold": (float, 0.0, 1.0),
            "abstract_threshold": (float, 0.0, 1.0),
            "kb_conf_thresh": (float, 0.0, 1.0),
            "similarity_threshold": (float, 0.0, 1.0),
            "centroid_sim_threshold": (float, 0.0, 1.0),
        },
        "static_verifier": {
            "min_confidence_threshold": (float, 0.0, 1.0),
            "negation_penalty": (float, 0.0, 1.0),
            "hypothesis_penalty": (float, 0.0, 1.0),
            "format_mismatch_penalty": (float, 0.0, 1.0),
            "cross_variable_penalty": (float, 0.0, 1.0),
            "mutually_exclusive_pairs": (list, None, None),
        },
        "extractor": {
            "supported_languages": (list, None, None),
            "extraction_variables": (list, None, None),
            "default_confidence_tiers": (dict, None, None),
        },
        "idle_trainer": {
            "idle_threshold_seconds": (float, 0.0, None),
            "check_interval_seconds": (float, 0.0, None),
            "max_training_duration_seconds": (float, 0.0, None),
            "consolidation_threshold": (float, 0.0, 1.0),
            "forgetting_threshold": (float, 0.0, 1.0),
            "strengthen_factor": (float, 0.0, None),
            "weaken_factor": (float, 0.0, None),
        },
        "curiosity": {
            "max_buffer_size": (int, 1, None),
            "curiosity_threshold": (float, 0.0, 1.0),
            "novelty_weight": (float, 0.0, 1.0),
            "uncertainty_weight": (float, 0.0, 1.0),
            "gain_weight": (float, 0.0, 1.0),
        },
        "cognitive_cycle": {
            "stage_confidence_defaults": (dict, None, None),
            "meta_confidence_weights": (dict, None, None),
        },
        "mood": {
            "default_focus": (float, 0.0, 1.0),
            "default_fatigue": (float, 0.0, 1.0),
            "default_curiosity": (float, 0.0, 1.0),
            "default_stability": (float, 0.0, 1.0),
        },
    }

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        auto_reload: bool = True,
        reload_interval_seconds: float = 5.0,
    ) -> None:
        """
        ConfigLoader 초기화.

        Args:
            config_path: 설정 파일 경로 (None이면 기본 경로 사용)
            auto_reload: 파일 변경 시 자동 재로드 여부
            reload_interval_seconds: 변경 확인 간격 (초)
        """
        if config_path is None:
            # 기본 경로: ai-brain/config/brain_config.json
            config_path = application_root(__file__) / "config" / "brain_config.json"
        self.config_path = Path(config_path)
        self.auto_reload = auto_reload
        self.reload_interval_seconds = reload_interval_seconds

        self._config: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._last_mtime: Optional[float] = None
        self._last_load_time: float = 0.0
        self._get_cache: dict[str, Any] = {}  # "section:key" -> 값

        self._load_config()

    def _load_config(self) -> None:
        """설정 파일을 로드한다."""
        with self._lock:
            try:
                if not self.config_path.exists():
                    print(f"  [경고] 설정 파일을 찾을 수 없음: {self.config_path}. 기본값 사용.")
                    self._config = dict(self._DEFAULTS)
                    return

                mtime = self.config_path.stat().st_mtime
                if self._last_mtime is not None and mtime == self._last_mtime:
                    return  # 변경 없음

                with open(self.config_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)

                # JSON 표준이 아닌 _comment 필드 제거 (호환성 확보)
                self._strip_comment_fields(loaded)

                # 기본값과 병합 (설정 파일의 값이 우선)
                self._config = self._deep_merge(dict(self._DEFAULTS), loaded)
                self._last_mtime = mtime
                self._last_load_time = time.time()

                # 필수 섹션 검증
                missing = [s for s in self._REQUIRED_SECTIONS if s not in self._config]
                if missing:
                    print(f"  [경고] 설정 파일에 필수 섹션 누락: {missing}. 기본값 사용.")
                    for s in missing:
                        self._config[s] = self._DEFAULTS[s]

                # 설정 값 검증 (타입, 범위)
                self._validate_config()

                # get 캐시 무효화 (설정 변경 시)
                self._get_cache.clear()

            except json.JSONDecodeError as e:
                print(f"  [오류] 설정 파일 파싱 실패: {e}. 기본값 사용.")
                self._config = dict(self._DEFAULTS)
            except Exception as e:
                print(f"  [오류] 설정 로드 실패: {e}. 기본값 사용.")
                self._config = dict(self._DEFAULTS)

    def _deep_merge(
        self, base: dict, override: dict
    ) -> dict:
        """두 딕셔너리를 재귀적으로 병합한다 (override가 우선)."""
        result = dict(base)
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _validate_config(self) -> None:
        """설정 값의 타입과 범위를 검증한다.

        검증 실패 시 경고 메시지를 출력하고 기본값으로 대체한다.
        """
        for section, keys in self._VALIDATION_SCHEMA.items():
            if section not in self._config:
                continue
            section_data = self._config[section]
            if not isinstance(section_data, dict):
                print(f"  [경고] 설정 섹션 '{section}'이 딕셔너리가 아님. 기본값 사용.")
                self._config[section] = dict(self._DEFAULTS.get(section, {}))
                continue
            for key, (expected_type, min_val, max_val) in keys.items():
                if key not in section_data:
                    continue
                value = section_data[key]
                # 타입 검증
                if not isinstance(value, expected_type):
                    print(
                        f"  [경고] 설정 '{section}.{key}' 타입 불일치: "
                        f"예상 {expected_type.__name__}, 실제 {type(value).__name__}. 기본값 사용."
                    )
                    section_data[key] = self._DEFAULTS.get(section, {}).get(key, value)
                    continue
                # 범위 검증 (숫자인 경우)
                if min_val is not None and isinstance(value, (int, float)):
                    if value < min_val:
                        print(
                            f"  [경고] 설정 '{section}.{key}' 값 {value}이 최소값 {min_val}보다 작음. "
                            f"최소값으로 대체."
                        )
                        section_data[key] = min_val
                if max_val is not None and isinstance(value, (int, float)):
                    if value > max_val:
                        print(
                            f"  [경고] 설정 '{section}.{key}' 값 {value}이 최대값 {max_val}보다 큼. "
                            f"최대값으로 대체."
                        )
                        section_data[key] = max_val

    @staticmethod
    def _strip_comment_fields(data: dict) -> None:
        """JSON 표준이 아닌 _comment 필드를 재귀적으로 제거한다."""
        if isinstance(data, dict):
            data.pop("_comment", None)
            for value in data.values():
                if isinstance(value, (dict, list)):
                    ConfigLoader._strip_comment_fields(value)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, (dict, list)):
                    ConfigLoader._strip_comment_fields(item)

    def _check_reload(self) -> None:
        """파일 변경 시 자동 재로드."""
        if not self.auto_reload:
            return
        if time.time() - self._last_load_time < self.reload_interval_seconds:
            return
        try:
            if self.config_path.exists():
                mtime = self.config_path.stat().st_mtime
                if self._last_mtime is None or mtime != self._last_mtime:
                    self._load_config()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 설정 접근 메서드
    # ------------------------------------------------------------------

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """
        섹션의 키 값을 반환.

        Args:
            section: 설정 섹션명 (예: "model", "static_verifier")
            key: 설정 키명
            default: 키가 없을 때 반환할 기본값

        Returns:
            설정 값 또는 default
        """
        self._check_reload()
        cache_key = f"{section}:{key}:{repr(default)}"
        with self._lock:
            if cache_key in self._get_cache:
                return self._get_cache[cache_key]
            section_data = self._config.get(section, {})
            if not isinstance(section_data, dict):
                value = default
            else:
                value = section_data.get(key, default)
            self._get_cache[cache_key] = value
            return value

    def get_section(self, section: str) -> dict[str, Any]:
        """
        전체 섹션을 반환.

        Args:
            section: 설정 섹션명

        Returns:
            섹션 딕셔너리 (복사본)
        """
        self._check_reload()
        with self._lock:
            section_data = self._config.get(section, {})
            if not isinstance(section_data, dict):
                return {}
            return dict(section_data)

    def get_int(self, section: str, key: str, default: int = 0) -> int:
        """정수 설정 값을 반환."""
        return int(self.get(section, key, default))

    def get_float(self, section: str, key: str, default: float = 0.0) -> float:
        """부동소수점 설정 값을 반환."""
        return float(self.get(section, key, default))

    def get_str(self, section: str, key: str, default: str = "") -> str:
        """문자열 설정 값을 반환."""
        return str(self.get(section, key, default))

    def get_bool(self, section: str, key: str, default: bool = False) -> bool:
        """불리언 설정 값을 반환."""
        return bool(self.get(section, key, default))

    def get_list(self, section: str, key: str, default: Optional[list] = None) -> list:
        """리스트 설정 값을 반환."""
        val = self.get(section, key, default if default is not None else [])
        return list(val) if val is not None else []

    def get_dict(self, section: str, key: str, default: Optional[dict] = None) -> dict:
        """딕셔너리 설정 값을 반환."""
        val = self.get(section, key, default if default is not None else {})
        return dict(val) if val is not None else {}

    def reload(self) -> bool:
        """강제 재로드. 변경이 있으면 True 반환."""
        try:
            if self.config_path.exists():
                mtime = self.config_path.stat().st_mtime
                if self._last_mtime is None or mtime != self._last_mtime:
                    self._load_config()
                    return True
        except Exception:
            pass
        return False

    def get_config_path(self) -> Path:
        """설정 파일 경로를 반환."""
        return self.config_path


# ---------------------------------------------------------------------------
# ConfigLoader는 싱글톤이 아님. 각 모듈은 자신의 ConfigLoader 인스턴스를
# 생성자 주입을 통해 받거나, 직접 인스턴스를 생성하여 사용한다.
# ---------------------------------------------------------------------------