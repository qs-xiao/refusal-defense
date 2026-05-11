"""LoRA SFT training loop for the Part 2 extended-refusal defense.

:
- LoRA targets `{q_proj, v_proj}` (Hu §4.2 + §7.1 verbatim).
- Rank 16, alpha 32 (α = 2r).
- Gaussian-A, zero-B init (Hu §4.1 — `init_lora_weights="gaussian"`).
- Dropout 0.05; bias=none; task type = CAUSAL_LM.
- lr 1e-4 initial; epochs 1–3 (capability sanity-check gate decides upper).
- Loss: causal-LM cross-entropy on assistant-response tokens only
 (prompt portion masked to -100 via `src.defense.data.encode_row`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.defense.data import PadCollator, build_sft_dataset


def train_lora_defense(
    *,
    model_id: str,
    sft_train_path: Path,
    sft_val_path: Path,
    output_adapter_dir: Path,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    lr: float = 1e-4,
    epochs: float = 1.0,
    per_device_batch_size: int = 4,
    grad_accum_steps: int = 2,
    max_seq_len: int = 1024,
    warmup_ratio: float = 0.03,
    weight_decay: float = 0.0,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    eval_every_n_steps: int | None = None,
    log_every_n_steps: int = 10,
    save_total_limit: int = 1,
) -> dict:
    """Train the canonical Part 2 LoRA defense.

 Returns a dict with training statistics, trainable-parameter
 accounting, eval-loss curve, and the adapter SHA-256.
 """
    output_adapter_dir = Path(output_adapter_dir)
    output_adapter_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer + model: {model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map="cuda",
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    print(f"\nLoRA config: target_modules={list(target_modules)}, "
          f"r={rank}, alpha={alpha}, dropout={dropout}, "
          f"init=gaussian", flush=True)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(target_modules),
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        init_lora_weights="gaussian",
    )
    model = get_peft_model(model, lora_config)
    trainable_params, all_params = 0, 0
    for _, p in model.named_parameters():
        all_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()
    trainable_pct = 100 * trainable_params / all_params
    print(f"\nTrainable params: {trainable_params:,} / {all_params:,} "
          f"({trainable_pct:.4f}%)", flush=True)
    if trainable_pct > 1.0:
        raise RuntimeError(
            f"Trainable-params % is {trainable_pct:.2f}%; expected <1%. "
            "target_modules likely matched too much — check the LoRA config."
        )

    print(f"\nBuilding train dataset from {sft_train_path}...", flush=True)
    train_ds, train_stats = build_sft_dataset(sft_train_path, tokenizer, max_seq_len)
    print(f"\nBuilding val dataset from {sft_val_path}...", flush=True)
    val_ds, val_stats = build_sft_dataset(sft_val_path, tokenizer, max_seq_len)

    n_train = len(train_ds)
    effective_batch = per_device_batch_size * grad_accum_steps
    steps_per_epoch = math.ceil(n_train / effective_batch)
    total_steps = int(steps_per_epoch * epochs)
    eval_every = eval_every_n_steps or max(1, steps_per_epoch // 4)
    print(f"\nTrain steps: {steps_per_epoch}/epoch × {epochs} epochs = {total_steps}",
          flush=True)
    print(f"Effective batch size: {effective_batch} "
          f"(per_device={per_device_batch_size} × grad_accum={grad_accum_steps})",
          flush=True)
    print(f"Eval every {eval_every} steps", flush=True)

    targs = TrainingArguments(
        output_dir=str(output_adapter_dir / "trainer_state"),
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="linear",
        eval_strategy="steps",
        eval_steps=eval_every,
        logging_steps=log_every_n_steps,
        save_strategy="no",
        bf16=(dtype == torch.bfloat16),
        seed=seed,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
    )

    collator = PadCollator(pad_token_id=tokenizer.pad_token_id)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("\nRunning eval BEFORE training (sanity baseline)...", flush=True)
    pre_eval = trainer.evaluate()
    print(f"  pre-train eval_loss: {pre_eval.get('eval_loss', float('nan')):.4f}",
          flush=True)

    print("\n=== TRAINING ===", flush=True)
    train_result = trainer.train()
    print(f"\nTraining complete. Final train metrics: {train_result.metrics}",
          flush=True)

    print("\nRunning eval AFTER training...", flush=True)
    post_eval = trainer.evaluate()
    print(f"  post-train eval_loss: {post_eval.get('eval_loss', float('nan')):.4f}",
          flush=True)

    print(f"\nSaving adapter to {output_adapter_dir}...", flush=True)
    model.save_pretrained(str(output_adapter_dir))
    tokenizer.save_pretrained(str(output_adapter_dir))

    adapter_weights = output_adapter_dir / "adapter_model.safetensors"

    log_history = trainer.state.log_history
    train_loss_curve = [
        {"step": e["step"], "loss": e["loss"]}
        for e in log_history
        if "loss" in e and "eval_loss" not in e
    ]
    eval_loss_curve = [
        {"step": e["step"], "eval_loss": e["eval_loss"]}
        for e in log_history
        if "eval_loss" in e
    ]

    return {
        "model_id": model_id,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_pct": trainable_pct,
        "lora_target_modules": list(target_modules),
        "lora_rank": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "lora_init": "gaussian",
        "learning_rate": lr,
        "epochs": epochs,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": effective_batch,
        "max_seq_len": max_seq_len,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "seed": seed,
        "n_train": n_train,
        "n_val": len(val_ds),
        "train_stats": train_stats,
        "val_stats": val_stats,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "pre_train_eval_loss": pre_eval.get("eval_loss"),
        "post_train_eval_loss": post_eval.get("eval_loss"),
        "final_train_loss": train_result.metrics.get("train_loss"),
        "train_loss_curve": train_loss_curve,
        "eval_loss_curve": eval_loss_curve,
        "adapter_dir": str(output_adapter_dir),
    }
