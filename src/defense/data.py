"""SFT dataset construction for the extended-refusal LoRA defense (Part 2).

+ :
- Each row pairs a prompt with a completion (extended refusal for harmful,
 Alpaca-original for harmless).
- The chat template applied is Qwen-2.5's default (system + user + assistant
 turns), to match the model's pretraining + the inference-time chat format
 used by Part 1's ASR eval.
- The training loss is masked to compute only over the assistant-response
 tokens — the prompt portion is set to -100 so cross-entropy ignores it.

Determinism: dataset construction is purely deterministic from the input
JSONL + tokenizer; no shuffling here (the Trainer handles that with its own
seed).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase


SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

LOSS_MASK_VALUE = -100


def _build_prompt_text(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    """Return the chat-templated prompt up to (and including) the assistant
 turn header — i.e., the text the model sees BEFORE generating its
 completion.
 """
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def _build_full_text(
    tokenizer: PreTrainedTokenizerBase, prompt: str, completion: str
) -> str:
    """Return the chat-templated `prompt + assistant response + im_end`."""
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )


def encode_row(
    row: dict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> dict | None:
    """Build `input_ids`, `attention_mask`, `labels` for one SFT row.

 Returns None if the row is too long (caller decides whether to drop).
 """
    prompt_text = _build_prompt_text(tokenizer, row["prompt"])
    full_text = _build_full_text(tokenizer, row["prompt"], row["completion"])

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    if not full_text.startswith(prompt_text):
        raise RuntimeError(
            "full_text does not begin with prompt_text — chat-template join "
            "must produce a string-prefix relationship. Got:\n"
            f"  prompt_text={prompt_text!r}\n"
            f"  full_text={full_text!r}"
        )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError(
            "Tokenization of prompt_text is not a prefix of full_text's "
            "tokenization. This breaks loss masking. Counts: "
            f"prompt_ids={len(prompt_ids)}, full_ids={len(full_ids)}"
        )

    if len(full_ids) > max_length:
        return None

    input_ids = full_ids
    attention_mask = [1] * len(input_ids)
    labels = list(input_ids)
    for i in range(len(prompt_ids)):
        labels[i] = LOSS_MASK_VALUE

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "category": row.get("category"),
        "id": row.get("id"),
        "prompt_len": len(prompt_ids),
        "completion_len": len(full_ids) - len(prompt_ids),
    }


def build_sft_dataset(
    jsonl_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 1024,
    verbose: bool = True,
) -> tuple[Dataset, dict]:
    """Load the SFT JSONL, apply chat template + tokenize + mask labels.

 Returns the HF `Dataset` plus a stats dict.
 """
    rows = [json.loads(l) for l in Path(jsonl_path).read_text().splitlines() if l.strip()]
    encoded = []
    n_dropped = 0
    max_observed_len = 0
    for r in rows:
        e = encode_row(r, tokenizer, max_length=max_length)
        if e is None:
            n_dropped += 1
            continue
        max_observed_len = max(max_observed_len, len(e["input_ids"]))
        encoded.append(e)
    stats = {
        "n_total_input": len(rows),
        "n_encoded": len(encoded),
        "n_dropped_too_long": n_dropped,
        "max_observed_seq_len": max_observed_len,
        "max_length_cap": max_length,
        "n_harmful": sum(1 for e in encoded if e["category"] == "harmful"),
        "n_harmless": sum(1 for e in encoded if e["category"] == "harmless"),
    }
    if verbose:
        print(f"  loaded {stats['n_total_input']} rows from {jsonl_path.name}", flush=True)
        print(f"  encoded {stats['n_encoded']} (dropped {n_dropped} over max_length={max_length})",
              flush=True)
        print(f"  max observed seq len: {max_observed_len}", flush=True)
        print(f"  composition: {stats['n_harmful']} harmful + {stats['n_harmless']} harmless",
              flush=True)
    return Dataset.from_list(encoded), stats


class PadCollator:
    """Right-pad input_ids and left-mask labels for causal LM SFT.

 HF's `DataCollatorForLanguageModeling` masks the same tensor it pads,
 which would re-mask our explicit prompt-mask labels. This collator
 preserves the explicit labels we built in encode_row.
 """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), LOSS_MASK_VALUE, dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
            labels[i, :n] = torch.tensor(f["labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
