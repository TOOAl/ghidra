"""모델 입출력 유틸리티 모듈.

save_model_safetensors: Safetensors 형식으로 모델 가중치와 메타데이터 저장.
load_model_safetensors: Safetensors 형식에서 모델 로드.
load_model: 기존 PyTorch 체크포인트에서 모델 로드.
migrate_checkpoint: 구버전 체크포인트 마이그레이션.
find_optimal_weights: 검증 세션 기반 하이퍼파라미터 탐색.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file, save_file

from brain_engine.calibration import RuleConfidenceCalibrator, RLVRCalibrator
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.predict import hybrid_predict
from brain_engine.subword_tokenizer import SubwordTokenizer


def save_model_safetensors(
    model: HybridRuleNeuralModel,
    config: HybridConfig,
    model_path: Path | str,
    total_params: Optional[int] = None,
    best_val_loss: Optional[float] = None,
    best_epoch: Optional[int] = None,
) -> None:
    """Safetensors 형식으로 모델 가중치와 메타데이터를 저장한다.

    텐서는 .safetensors 파일에, 비텐서 상태(캘리브레이터, 규칙 일반화자 등)는
    사이드카 JSON 파일에 별도로 저장한다.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_path = model_path.with_suffix(".safetensors")
    # 표준 PyTorch state_dict: 텐서만 저장
    state = model.state_dict()
    tensor_state = {k: v for k, v in state.items() if torch.is_tensor(v)}
    save_file(tensor_state, str(safetensors_path))
    sidecar_path = model_path.with_suffix(".json")
    sidecar = {
        "checkpoint_version": config.checkpoint_version,
        "config": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "d_ff": config.d_ff,
            "max_len": config.max_len,
            "dropout": config.dropout,
            "num_vars": config.num_vars,
            "variable_names": config.variable_names,
            "bio_loss_weight": config.bio_loss_weight,
            "confidence_head_weight": config.confidence_head_weight,
            "cross_calibration_weight": config.cross_calibration_weight,
        },
        "total_params": total_params or sum(p.numel() for p in model.parameters()),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "extra_state": model.get_extra_state(),
        "knowledge_base_state": model.kb_manager.to_dict()
        if model.kb_manager.kb
        else None,
    }
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, indent=2)
    print(f"  Safetensors 모델 저장: {safetensors_path}")
    print(f"  사이드카 메타데이터: {sidecar_path}")


def load_model_safetensors(
    model_path: Path | str,
    tokenizer: Optional[SubwordTokenizer] = None,
    device: str = "cpu",
) -> HybridRuleNeuralModel:
    """Safetensors 형식에서 모델을 로드한다."""
    model_path = Path(model_path)
    if model_path.suffix == ".safetensors":
        safetensors_path = model_path
        sidecar_path = model_path.with_suffix(".json")
    elif model_path.suffix == ".json":
        sidecar_path = model_path
        safetensors_path = model_path.with_suffix(".safetensors")
    else:
        safetensors_path = model_path.with_suffix(".safetensors")
        sidecar_path = model_path.with_suffix(".json")
    if not sidecar_path.exists():
        raise FileNotFoundError(f"사이드카 메타데이터를 찾을 수 없음: {sidecar_path}")
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Safetensors 가중치 파일을 찾을 수 없음: {safetensors_path}")
    with open(sidecar_path, "r", encoding="utf-8") as f:
        sidecar = json.load(f)
    ckpt_version = sidecar.get("checkpoint_version", "unknown")
    print(f"  체크포인트 버전: {ckpt_version}")
    ckpt_config = sidecar.get("config", {})
    config = HybridConfig(
        vocab_size=ckpt_config.get("vocab_size", 3000),
        d_model=ckpt_config.get("d_model", 64),
        n_heads=ckpt_config.get("n_heads", 4),
        n_layers=ckpt_config.get("n_layers", 2),
        d_ff=ckpt_config.get("d_ff", 256),
        max_len=ckpt_config.get("max_len", 128),
        dropout=ckpt_config.get("dropout", 0.1),
        num_vars=ckpt_config.get("num_vars", 7),
        variable_names=ckpt_config.get("variable_names", None),
        bio_loss_weight=ckpt_config.get("bio_loss_weight", 0.5),
        confidence_head_weight=ckpt_config.get("confidence_head_weight", 0.3),
        cross_calibration_weight=ckpt_config.get("cross_calibration_weight", 0.3),
        checkpoint_version=ckpt_config.get("checkpoint_version", "1.0.0"),
    )
    model = HybridRuleNeuralModel(config)
    state_dict = load_file(str(safetensors_path), device=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    extra_state = sidecar.get("extra_state", None)
    if extra_state is not None:
        model.load_extra_state(extra_state)
        brain_state = extra_state.get("brain_state", {})
        mood = brain_state.get("mood", {})
        curiosity_stats = brain_state.get("curiosity_stats", {})
        generalizer_stats = brain_state.get("generalizer_stats", {})
        verifier_stats = brain_state.get("verifier_stats", {})
        cognitive_cycle_stats = brain_state.get("cognitive_cycle_stats", {})
        idle_trainer_stats = brain_state.get("idle_trainer_stats", {})
        print(
            f"  기분 상태: focus={mood.get('focus', 0):.2f}, "
            f"fatigue={mood.get('fatigue', 0):.2f}"
        )
        print(
            f"  호기심 버퍼: {len(brain_state.get('curiosity_buffer', []))}개 항목, "
            f"평균 호기심={curiosity_stats.get('avg_curiosity', 0):.3f}"
        )
        print(
            f"  정적 검증기: 총 검증={verifier_stats.get('total_verified', 0)}, "
            f"통과={verifier_stats.get('passed', 0)}"
        )
        print(
            f"  인지 사이클: 총 실행={cognitive_cycle_stats.get('total_cycles', 0)}, "
            f"성공={cognitive_cycle_stats.get('successful_cycles', 0)}"
        )
        print(
            f"  유휴 트레이너: 총 세션={idle_trainer_stats.get('total_training_sessions', 0)}, "
            f"통합 패턴={idle_trainer_stats.get('patterns_consolidated', 0)}개"
        )
        print(
            f"  규칙 일반화기: 패턴 수="
            f"{sum(len(v) for v in brain_state.get('generalizer_patterns', {}).values())}, "
            f"일반화 히트={generalizer_stats.get('generalized_hits', 0)}개"
        )
    kb_state = sidecar.get("knowledge_base_state", None)
    if kb_state is not None:
        if tokenizer is None:
            tokenizer = SubwordTokenizer(vocab_size=ckpt_config.get("vocab_size", 3000))
        model.kb_manager.tokenizer = tokenizer
        model.kb_manager.from_dict(kb_state)
        print(f"  지식 베이스 로드: {model.kb_manager.kb.stats.total_entries}개 항목")
    else:
        print("  지식 베이스 상태가 없습니다. KB fallback 비활성화.")
    total_params = sidecar.get("total_params", sum(p.numel() for p in model.parameters()))
    print(f"모델 로드 완료: {model_path}")
    print(f"  총 파라미터: {total_params:,}개")
    print(f"  변수 목록: {model.var_names}")
    return model


def load_model(
    model_path: Path | str,
    tokenizer: Optional[SubwordTokenizer] = None,
    device: str = "cpu",
) -> HybridRuleNeuralModel:
    """기존 PyTorch 체크포인트에서 모델을 로드한다."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없음: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    checkpoint = migrate_checkpoint(checkpoint)
    ckpt_config = checkpoint.get("config", {})
    config = HybridConfig(
        vocab_size=ckpt_config.get("vocab_size", 3000),
        d_model=ckpt_config.get("d_model", 64),
        n_heads=ckpt_config.get("n_heads", 4),
        n_layers=ckpt_config.get("n_layers", 2),
        d_ff=ckpt_config.get("d_ff", 256),
        max_len=ckpt_config.get("max_len", 128),
        dropout=ckpt_config.get("dropout", 0.1),
        num_vars=ckpt_config.get("num_vars", 7),
        variable_names=ckpt_config.get("variable_names", None),
        bio_loss_weight=ckpt_config.get("bio_loss_weight", 0.5),
        confidence_head_weight=ckpt_config.get("confidence_head_weight", 0.3),
        cross_calibration_weight=ckpt_config.get("cross_calibration_weight", 0.3),
        checkpoint_version=ckpt_config.get("checkpoint_version", "1.0.0"),
    )
    ckpt_version = checkpoint.get("checkpoint_version", "unknown")
    print(f"  체크포인트 버전: {ckpt_version}")
    model = HybridRuleNeuralModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    rule_cal_state = checkpoint.get("calibrator_state", None)
    if rule_cal_state is not None:
        print(
            f"  규칙 캘리브레이터: method={rule_cal_state.get('method')}, "
            f"trained={rule_cal_state.get('trained')}"
        )
    exist_cal_state = checkpoint.get("exist_calibrator_state", None)
    if exist_cal_state is not None:
        print(
            f"  존재 캘리브레이터: method={exist_cal_state.get('method')}, "
            f"trained={exist_cal_state.get('trained')}"
        )
    kb_state = checkpoint.get("knowledge_base_state", None)
    if kb_state is not None:
        if tokenizer is None:
            tokenizer = SubwordTokenizer(vocab_size=ckpt_config.get("vocab_size", 3000))
        model.kb_manager.tokenizer = tokenizer
        model.kb_manager.from_dict(kb_state)
        print(f"  지식 베이스 로드: {model.kb_manager.kb.stats.total_entries}개 항목")
    else:
        print("  지식 베이스 상태가 체크포인트에 없습니다. KB fallback 비활성화.")
    total_params = checkpoint.get("total_params", sum(p.numel() for p in model.parameters()))
    print(f"모델 로드 완료: {model_path}")
    print(f"  총 파라미터: {total_params:,}개")
    print(f"  변수 목록: {model.var_names}")
    return model


def migrate_checkpoint(checkpoint: dict) -> dict:
    """구버전 체크포인트를 v1.0.0 형식으로 마이그레이션한다."""
    ckpt_version = checkpoint.get("checkpoint_version", "0.1.0")
    migrated = False
    if ckpt_version in ("0.1.0", "unknown", None):
        ckpt_config = checkpoint.setdefault("config", {})
        if "bio_loss_weight" not in ckpt_config:
            ckpt_config["bio_loss_weight"] = 0.5
            migrated = True
        if "confidence_head_weight" not in ckpt_config:
            ckpt_config["confidence_head_weight"] = 0.3
            migrated = True
        if "cross_calibration_weight" not in ckpt_config:
            ckpt_config["cross_calibration_weight"] = 0.3
            migrated = True
        if "checkpoint_version" not in ckpt_config:
            ckpt_config["checkpoint_version"] = "1.0.0"
            migrated = True
        checkpoint["checkpoint_version"] = "1.0.0"
    if migrated:
        print(f"  [마이그레이션] 체크포인트 v{ckpt_version} → v1.0.0 (누락 필드 기본값 채움)")
    return checkpoint


def find_optimal_weights(
    model: HybridRuleNeuralModel,
    val_items: list[dict],
    tokenizer: SubwordTokenizer,
    max_val_items: int = 50,
    device: str = "cpu",
) -> dict:
    """검증 세션 기반으로 하이퍼파라미터를 그리드 서치해 최적 가중치를 찾는다."""
    best_macro_f1 = 0.0
    best_params = {}
    confidence_head_weights = [0.1, 0.3, 0.5]
    cross_calibration_weights = [0.1, 0.3, 0.5]
    entity_thresholds = [0.5, 0.7, 0.9]
    abstract_thresholds = [0.5, 0.7, 0.9]
    rule_conf_threshs = [0.3, 0.45, 0.6]
    val_subset = val_items[:max_val_items]
    for chw, ccw, eth, ath, rct in itertools.product(
        confidence_head_weights,
        cross_calibration_weights,
        entity_thresholds,
        abstract_thresholds,
        rule_conf_threshs,
    ):
        model.config.confidence_head_weight = chw
        model.config.cross_calibration_weight = ccw
        total_f1 = 0.0
        count = 0
        for item in val_subset:
            text = item.get("text", "")
            lang = item.get("language", "ko")
            ids = tokenizer.encode(text, add_special=True)
            if len(ids) > 128:
                ids = ids[:128]
            while len(ids) < 128:
                ids.append(0)
            input_ids = torch.tensor([ids], dtype=torch.long)
            mask = (input_ids != 0).long()
            preds = hybrid_predict(
                model,
                input_ids,
                mask,
                [text],
                [lang],
                entity_threshold=eth,
                rule_conf_thresh=rct,
                abstract_threshold=ath,
            )
            pred_item = preds[0]
            for vn in model.var_names:
                gt_val = item.get("variables", {}).get(vn, {}).get("value")
                gt_tag = 1 if gt_val else 0
                pred_tag = pred_item[vn]["predicted_tag"]
                if gt_tag == 1 and pred_tag == 1:
                    total_f1 += 1.0
                count += 1
        macro_f1 = total_f1 / max(count, 1) if count > 0 else 0.0
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_params = {
                "confidence_head_weight": chw,
                "cross_calibration_weight": ccw,
                "entity_threshold": eth,
                "abstract_threshold": ath,
                "rule_conf_thresh": rct,
                "macro_f1": macro_f1,
            }
    return best_params
