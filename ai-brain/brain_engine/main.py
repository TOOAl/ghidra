"""메인 학습/평가 스크립트.

하이브리드 규칙+신경망 모델의 전체 학습 파이프라인을 실행한다.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from brain_engine.data_utils import (
    items_to_tensors_hybrid,
    load_items_all,
    stratified_split,
)
from brain_engine.io_utils import find_optimal_weights, save_model_safetensors
from brain_engine.label import BIOLabelGenerator  # noqa: F401  (type hint compatibility)
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.subword_tokenizer import SubwordTokenizer

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    print("=" * 70)
    print("🔀 하이브리드 규칙+신경망 모델 (순수 Python)")
    print("=" * 70)
    print("명시적 변수: 규칙 기반 / 추상적 변수: 신경망")
    print()
    print("[1단계] 주석 데이터 로드")
    print("-" * 70)
    items, tokenizer = load_items_all()
    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return
    print()
    print("[2단계] 계층적 데이터 분할")
    print("-" * 70)
    train_items, val_items = stratified_split(items, train_ratio=0.8, seed=42)
    print()
    print("[3단계] 텐서 변환")
    print("-" * 70)
    config_for_tensors = HybridConfig()
    (
        train_input_ids,
        train_targets,
        train_texts,
        train_langs,
        _train_bio_stats,
    ) = items_to_tensors_hybrid(
        train_items, tokenizer, max_len=128, var_names=config_for_tensors.variable_names
    )
    (
        val_input_ids,
        val_targets,
        val_texts,
        val_langs,
        _val_bio_stats,
    ) = items_to_tensors_hybrid(
        val_items, tokenizer, max_len=128, var_names=config_for_tensors.variable_names
    )
    print(f"  학습 입력: {train_input_ids.shape}")
    print(f"  검증 입력: {val_input_ids.shape}")
    print()
    print("[4단계] 하이브리드 모델 생성")
    print("-" * 70)
    config = HybridConfig(
        vocab_size=3000,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        max_len=128,
        dropout=0.1,
    )
    model = HybridRuleNeuralModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터: {total_params:,}개")
    print()
    print("[5단계] 하이브리드 모델 학습")
    print("-" * 70)
    device = torch.device("cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-3,
        weight_decay=1e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=20, eta_min=1e-6
    )
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 15
    patience_counter = 0
    min_delta = 1e-4
    best_model_state = None
    num_epochs = 15
    batch_size = 128
    start_time = time.time()
    var_list = model.var_names
    for epoch in range(num_epochs):
        model.train()
        num_items = train_input_ids.size(0)
        num_batches = (num_items + batch_size - 1) // batch_size
        indices = torch.randperm(num_items)
        total_loss = 0.0
        for b in range(num_batches):
            batch_indices = indices[b * batch_size : (b + 1) * batch_size]
            input_ids_batch = train_input_ids[batch_indices].to(device)
            mask = (input_ids_batch != 0).long()
            batch_targets = {}
            for vi in range(7):
                batch_targets[vi] = {
                    "exist": train_targets[vi]["exist"][batch_indices].to(device),
                    "bio": train_targets[vi]["bio"][batch_indices].to(device),
                }
            korean_targets = {}
            for vi in range(7):
                korean_targets[var_list[vi]] = batch_targets[vi]
            optimizer.zero_grad()
            output = model(input_ids_batch, mask)
            from brain_engine.data_utils import compute_hybrid_loss

            loss = compute_hybrid_loss(
                output_logits=output,
                targets=korean_targets,
                device=str(device),
                focal_alpha=0.25,
                focal_gamma=2.0,
                exist_loss_weight=1.0,
                bio_loss_weight=config.bio_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_train = total_loss / max(num_batches, 1)
        model.eval()
        with torch.no_grad():
            val_mask = (val_input_ids != 0).long()
            val_output = model(val_input_ids, val_mask)
            korean_val = {}
            for vi in range(7):
                korean_val[var_list[vi]] = {
                    "exist": val_targets[vi]["exist"].to(device),
                    "bio": val_targets[vi]["bio"].to(device),
                }
            val_loss = compute_hybrid_loss(
                output_logits=val_output,
                targets=korean_val,
                device=str(device),
                focal_alpha=0.25,
                focal_gamma=2.0,
                exist_loss_weight=1.0,
                bio_loss_weight=config.bio_loss_weight,
            )
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }
        else:
            patience_counter += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1:3d}/15: Train={avg_train:.4f}, Val={val_loss:.4f} "
                f"(patience: {patience_counter}/{patience})",
                flush=True,
            )
        scheduler.step()
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    elapsed = time.time() - start_time
    print(f"\n학습 시간: {elapsed:.1f}초")
    print(f"  최고 검증 손실: {best_val_loss:.4f} (Epoch {best_epoch})")
    print()
    print("[5-1단계] 최적 가중치 탐색 (Grid Search)")
    print("-" * 70)
    best_params = find_optimal_weights(
        model,
        val_items,
        tokenizer,
        max_val_items=50,
        device=str(device),
    )
    print(f"  적용된 confidence_head_weight: {best_params['confidence_head_weight']}")
    print(f"  적용된 cross_calibration_weight: {best_params['cross_calibration_weight']}")
    print(f"  적용된 entity_threshold: {best_params['entity_threshold']}")
    print(f"  적용된 abstract_threshold: {best_params['abstract_threshold']}")
    print(f"  적용된 rule_conf_thresh: {best_params['rule_conf_thresh']}")
    print(f"  최고 Macro F1: {best_params['macro_f1']:.4f}")
    print()
    print("[6-1단계] 규칙 신뢰도 캘리브레이터 학습")
    print("-" * 70)
    var_names = model.var_names
    calib_confidences = []
    calib_accuracies = []
    ext = model.rule_extractor
    for item in train_items:
        text = item.get("text", "")
        lang = item.get("language", "ko")
        rule_result = ext.extract(text, lang)
        for vn in var_names:
            gt_val = item.get("variables", {}).get(vn, {}).get("value")
            rule_val, rule_conf = rule_result[vn]
            if gt_val is None:
                if rule_val is not None:
                    calib_confidences.append(rule_conf)
                    calib_accuracies.append(0.0)
            else:
                if rule_val is not None:
                    calib_confidences.append(rule_conf)
                    calib_accuracies.append(1.0 if rule_val == gt_val else 0.0)
    print(f"  캘리브레이션 샘플: {len(calib_confidences)}개")
    print(
        f"  정확: {sum(1 for a in calib_accuracies if a == 1.0)}개, "
        f"오류: {sum(1 for a in calib_accuracies if a == 0.0)}개"
    )
    model.rule_calibrator.fit(calib_confidences, calib_accuracies)
    print(f"  캘리브레이터 학습 완료 (method={model.rule_calibrator.method})")
    print()
    print("[규칙 일반화 학습] 규칙 추출 결과 누적 중...")
    gen_ext = model.rule_extractor
    gen_count = 0
    for item in train_items:
        text = item.get("text", "")
        lang = item.get("language", "ko")
        rule_result = gen_ext.extract(text, lang)
        for vn in var_names:
            rule_val, rule_conf = rule_result[vn]
            if rule_val is not None:
                gt_val = item.get("variables", {}).get(vn, {}).get("value")
                is_correct = None if gt_val is None else (rule_val == gt_val)
                model.rule_generalizer.add_extraction(
                    text=text,
                    value=rule_val,
                    var_name=vn,
                    confidence=rule_conf,
                    lang=lang,
                    is_correct=is_correct,
                )
                gen_count += 1
    print(f"  규칙 일반화 패턴 학습 완료: {gen_count}개 추출 결과 누적")
    gen_stats = model.rule_generalizer.get_stats()
    print(
        f"  변수별 패턴 수: {gen_stats['vars_with_patterns']}개 변수, "
        f"총 {gen_stats['total_patterns']}개 패턴"
    )
    print()
    print("[6-1-2단계] 신경망 존재 확률 캘리브레이터 학습")
    print("-" * 70)
    model.eval()
    exist_calib_confidences = []
    exist_calib_accuracies = []
    with torch.no_grad():
        for b in range(0, len(train_input_ids), batch_size):
            batch_ids = train_input_ids[b : b + batch_size].to(device)
            batch_mask = (batch_ids != 0).long()
            batch_output = model(batch_ids, batch_mask)
            for vi in range(7):
                var_name = var_names[vi]
                batch_probs_var = torch.softmax(
                    batch_output["exist_logits"][var_name], dim=-1
                )[:, 1]
                exist_labels = train_targets[vi]["exist"][
                    b : b + batch_size
                ].tolist()
                exist_calib_confidences.extend(batch_probs_var.tolist())
                exist_calib_accuracies.extend(exist_labels)
    print(f"  캘리브레이션 샘플: {len(exist_calib_confidences)}개")
    model.exist_calibrator.fit(exist_calib_confidences, exist_calib_accuracies)
    print(f"  존재 캘리브레이터 학습 완료 (method={model.exist_calibrator.method})")
    model.rule_calibrator.set_partner_calibrator(model.exist_calibrator)
    model.exist_calibrator.set_partner_calibrator(model.rule_calibrator)
    print("  캘리브레이터 교차 보정 연결 완료 (rule ↔ exist)")
    print()
    print("[6-1-3단계] RLVR 기반 동적 보정")
    print("-" * 70)
    rlvr = model.rlvr_calibrator
    rlvr_update_count = 0
    model.eval()
    with torch.no_grad():
        for item in val_items[:50]:
            text = item.get("text", "")
            lang = item.get("language", "ko")
            rule_result = model.rule_extractor.extract(text, lang)
            for vn in var_names:
                gt_val = item.get("variables", {}).get(vn, {}).get("value")
                gt_tag = 1 if gt_val else 0
                rule_val, rule_conf = rule_result[vn]
                if rule_val is not None:
                    prediction_tag = 1 if rule_val == gt_val else 0
                    adjusted_conf = rlvr.update_with_verifiable_reward(
                        raw_confidence=rule_conf,
                        prediction=prediction_tag,
                        ground_truth=gt_tag,
                        source="rule",
                    )
                    rlvr_update_count += 1
    print(f"  RLVR 업데이트 횟수: {rlvr_update_count}개")
    print(f"  RLVR trained: {rlvr._trained}")
    print(
        f"  평균 보상: {sum(rlvr.reward_history) / max(len(rlvr.reward_history), 1):.3f}"
    )
    print()
    print("[6-2단계] 양자화 지식 베이스 구축")
    print("-" * 70)
    model.kb_manager.tokenizer = tokenizer
    model.kb_manager.populate(train_items, config.variable_names, encoder=model.encoder)
    print()
    print("[6단계] 모델 저장")
    print("-" * 70)
    model_dir = Path(_PIPELINE_ROOT) / "models" / "hybrid"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "hybrid_rule_neural.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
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
            "total_params": total_params,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "checkpoint_version": config.checkpoint_version,
            "calibrator_state": model.rule_calibrator.get_state(),
            "exist_calibrator_state": model.exist_calibrator.get_state(),
            "rlvr_calibrator_state": model.rlvr_calibrator.get_state(),
            "rule_generalizer_state": model.rule_generalizer.get_state(),
            "knowledge_base_state": model.kb_manager.to_dict()
            if model.kb_manager.kb
            else None,
        },
        model_path,
    )
    print(f"  ✅ 모델 저장: {model_path}")
    safetensors_path = model_dir / "hybrid_rule_neural.safetensors"
    save_model_safetensors(
        model,
        config,
        safetensors_path,
        total_params=total_params,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
    )
    print()
    print("=" * 70)
    print("✅ 하이브리드 모델 학습 완료!")
    print("다음 단계: 하이브리드 모델 평가")
    print("=" * 70)


if __name__ == "__main__":
    main()
