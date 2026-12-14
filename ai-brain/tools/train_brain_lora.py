#!/usr/bin/env python3
"""Offline LoRA specialization for a local causal language model.

This produces a PEFT adapter, not a merged model or a Windows runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "너는 근거를 중시하는 개인 지식 두뇌의 한국어 도우미다. "
    "확인한 사실, 추론, 아직 모르는 점을 구분한다. 실행·다운로드·검사·분석은 "
    "실제 증거가 있을 때만 완료했다고 말한다. 변하는 사실은 기억 저장소에서 "
    "검색해 사용하고, 비밀·자격 증명을 요구하거나 노출하지 않는다. "
    "불확실하면 짧게 인정하고 확인에 필요한 자료나 다음 행동을 말한다."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: each row must be an object")
            row_id = row.get("id")
            messages = row.get("messages")
            if not isinstance(row_id, str) or not row_id.strip():
                raise ValueError(f"{path}:{line_no}: non-empty id required")
            if row_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {row_id!r}")
            seen.add(row_id)
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: messages must contain user and assistant turns")
            roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
            contents = [m.get("content") if isinstance(m, dict) else None for m in messages]
            if roles[-1] != "assistant" or not isinstance(contents[-1], str) or not contents[-1].strip():
                raise ValueError(f"{path}:{line_no}: final turn must be a non-empty assistant message")
            if "user" not in roles[:-1]:
                raise ValueError(f"{path}:{line_no}: at least one user turn is required")
            if any(role not in {"user", "assistant"} for role in roles):
                raise ValueError(f"{path}:{line_no}: only user/assistant turns are accepted")
            if any(not isinstance(content, str) or not content.strip() for content in contents):
                raise ValueError(f"{path}:{line_no}: every message needs non-empty text content")
            rows.append({"id": row_id, "messages": messages})
    if not rows:
        raise ValueError(f"{path}: no examples found")
    return rows


def validate_split(train: list[dict[str, Any]], evaluation: list[dict[str, Any]]) -> None:
    train_ids = {row["id"] for row in train}
    overlap = train_ids.intersection(row["id"] for row in evaluation)
    if overlap:
        raise ValueError(f"train/eval ID overlap: {', '.join(sorted(overlap))}")


def _template_ids(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    kwargs = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    try:
        result = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        result = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(result, dict) or hasattr(result, "keys"):
        result = result["input_ids"]
    elif hasattr(result, "input_ids"):
        result = result.input_ids
    if hasattr(result, "tolist"):
        result = result.tolist()
    if result and isinstance(result[0], list):
        result = result[0]
    return [int(token) for token in result]


def encode_example(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, Any]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *row["messages"]]
    full_ids = _template_ids(tokenizer, messages, add_generation_prompt=False)
    prompt_ids = _template_ids(tokenizer, messages[:-1], add_generation_prompt=True)
    if len(prompt_ids) > len(full_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"{row['id']}: model chat template does not preserve the prompt as a prefix; "
            "refusing to mask the wrong training tokens"
        )
    if len(full_ids) > max_length:
        raise ValueError(
            f"{row['id']}: {len(full_ids)} tokens exceeds max_length={max_length}; "
            "increase --max-length rather than silently truncating the answer"
        )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if not any(token != -100 for token in labels):
        raise ValueError(f"{row['id']}: no assistant tokens remain for training")
    return {"id": row["id"], "input_ids": full_ids, "labels": labels}


def encode_rows(tokenizer: Any, rows: list[dict[str, Any]], max_length: int) -> list[dict[str, Any]]:
    return [encode_example(tokenizer, row, max_length) for row in rows]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _weight_manifest(model_dir: Path) -> list[dict[str, Any]]:
    weight_files = sorted(
        path for path in model_dir.iterdir()
        if path.is_file() and (
            path.suffix == ".safetensors"
            or path.name == "pytorch_model.bin"
            or (path.name.startswith("pytorch_model-") and path.suffix == ".bin")
        )
    )
    if not weight_files:
        raise FileNotFoundError(f"no local safetensors/PyTorch weight files under {model_dir}")
    return [
        {"file": path.name, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in weight_files
    ]


def _resolve_dtype(torch: Any, name: str) -> Any:
    if name == "auto":
        return "auto"
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _collate(torch: Any, rows: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    width = max(len(row["input_ids"]) for row in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        size = len(row["input_ids"])
        input_ids[index, :size] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[index, :size] = torch.tensor(row["labels"], dtype=torch.long)
        attention_mask[index, :size] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def _loss_and_tokens(torch: Any, model: Any, batch: dict[str, Any], device: Any) -> tuple[Any, int]:
    moved = {key: value.to(device) for key, value in batch.items()}
    output = model(**moved)
    target_count = int((moved["labels"][:, 1:] != -100).sum().item())
    if target_count <= 0:
        raise ValueError("batch has no assistant target tokens")
    return output.loss, target_count


def _evaluate(torch: Any, model: Any, rows: list[dict[str, Any]], tokenizer: Any, device: Any) -> float:
    model.eval()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for row in rows:
            batch = _collate(torch, [row], pad_id)
            loss, count = _loss_and_tokens(torch, model, batch, device)
            total_loss += float(loss.float().item()) * count
            total_tokens += count
    return total_loss / max(total_tokens, 1)


def _run_training(args: argparse.Namespace, train_path: Path, eval_path: Path) -> None:
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install requirements-brain-training.txt "
            "on a dedicated training machine; target Windows PCs do not need them."
        ) from exc

    train_rows = load_jsonl(train_path)
    eval_rows = load_jsonl(eval_path)
    validate_split(train_rows, eval_rows)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_encoded = encode_rows(tokenizer, train_rows, args.max_length)
    eval_encoded = encode_rows(tokenizer, eval_rows, args.max_length)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cpu" and args.dtype == "fp16":
        raise RuntimeError("CPU fp16 training is unsupported by this script; use auto, bf16, or fp32")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=_resolve_dtype(torch, args.dtype),
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    if args.gradient_checkpointing:
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    base_model.to(device)
    base_eval_loss = _evaluate(torch, base_model, eval_encoded, tokenizer, device)

    target_modules = [item.strip() for item in args.target_modules.split(",") if item.strip()]
    if not target_modules:
        raise ValueError("at least one --target-modules entry is required")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA created no trainable parameters; check target module names")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    num_batches = math.ceil(len(train_encoded) / args.batch_size)

    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train_encoded)))
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        for batch_index, start in enumerate(range(0, len(order), args.batch_size)):
            indices = order[start : start + args.batch_size]
            batch_rows = [train_encoded[index] for index in indices]
            batch = _collate(torch, batch_rows, pad_id)
            loss, _ = _loss_and_tokens(torch, model, batch, device)
            group_start = (batch_index // args.gradient_accumulation) * args.gradient_accumulation
            group_size = min(args.gradient_accumulation, num_batches - group_start)
            (loss / group_size).backward()
            should_step = (
                (batch_index + 1) % args.gradient_accumulation == 0
                or batch_index + 1 == num_batches
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            print(
                f"epoch={epoch + 1}/{args.epochs} batch={batch_index + 1}/{num_batches} "
                f"loss={float(loss.detach().float().item()):.4f}",
                flush=True,
            )

    final_eval_loss = _evaluate(torch, model, eval_encoded, tokenizer, device)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        model.save_pretrained(output, safe_serialization=True)
        tokenizer.save_pretrained(output)
        license_path = Path(args.base_model) / "LICENSE"
        if license_path.is_file():
            shutil.copy2(license_path, output / "LICENSE.base.txt")
        artifacts = [
            {
                "file": path.relative_to(output).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "BRAIN_LORA_MANIFEST.json"
        ]
        manifest = {
            "format": "brain-specialist-lora-v1",
            "status": "experimental_adapter_not_a_windows_runtime",
            "base_model_id": args.base_id,
            "base_license": "See LICENSE.base.txt; verify exact model revision before distribution",
            "base_weights": _weight_manifest(Path(args.base_model)),
            "train_examples": len(train_rows),
            "eval_examples": len(eval_rows),
            "train_sha256": _sha256(train_path),
            "eval_sha256": _sha256(eval_path),
            "epochs": args.epochs,
            "rank": args.rank,
            "alpha": args.alpha,
            "target_modules": target_modules,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing,
            "device": str(device),
            "dtype": args.dtype,
            "base_eval_loss": base_eval_loss,
            "adapter_eval_loss": final_eval_loss,
            "behavioral_evaluation": {
                "status": "not_run",
                "note": "Held-out loss is not a behavioral release gate; review generated outputs separately.",
            },
            "release_eligible": False,
            "artifacts": artifacts,
            "notes": [
                "Adapter only; base weights are not included.",
                "Held-out loss is not a behavioral or Windows-runtime certification.",
                "Review generated answers before using or distributing this adapter.",
            ],
        }
        (output / "BRAIN_LORA_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "base_eval_loss": base_eval_loss, "adapter_eval_loss": final_eval_loss}, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True, help="local Hugging Face model directory; network is disabled")
    parser.add_argument("--base-id", default="Qwen/Qwen3-0.6B", help="human-readable base model/revision label for the manifest")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="new adapter output directory; required for training")
    parser.add_argument("--validate-only", action="store_true", help="validate chat data and tokenization without loading model weights")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    train_path, eval_path = args.train_file.resolve(), args.eval_file.resolve()
    try:
        train_rows = load_jsonl(train_path)
        eval_rows = load_jsonl(eval_path)
        validate_split(train_rows, eval_rows)
        if args.max_length < 16 or args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
            raise ValueError("max-length must be >=16; epochs, batch-size, and gradient-accumulation must be positive")
        if args.rank < 1 or args.alpha < 1 or args.threads < 1:
            raise ValueError("rank, alpha, and threads must be positive")
        if args.validate_only:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
            train_encoded = encode_rows(tokenizer, train_rows, args.max_length)
            eval_encoded = encode_rows(tokenizer, eval_rows, args.max_length)
            print(json.dumps({
                "status": "data_and_template_validated",
                "train_examples": len(train_encoded),
                "eval_examples": len(eval_encoded),
                "max_train_tokens": max(map(lambda row: len(row["input_ids"]), train_encoded)),
                "max_eval_tokens": max(map(lambda row: len(row["input_ids"]), eval_encoded)),
                "train_sha256": _sha256(train_path),
                "eval_sha256": _sha256(eval_path),
                "training_performed": False,
            }, ensure_ascii=False, indent=2))
            return 0
        if args.output is None:
            raise ValueError("--output is required unless --validate-only is used")
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
        _run_training(args, train_path, eval_path)
    except Exception as exc:
        print(f"[brain-lora] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
