"""Refusal-direction extraction (Part 1).

Implements the Arditi-style protocol pinned by :
 1. Compute candidate diff-of-means directions at every (pos, layer)
 across the post-instruction `eoi_toks` (per the Qwen-2.5 chat
 template, 3 positions: <|im_start|>, assistant, \\n).
 2. Score each candidate by (a) ablation-refusal-score on harmful val
 prompts, (b) steering-refusal-score on harmless val prompts,
 (c) ablation-KL-divergence on harmless val prompts.
 3. Filter (prune last 20% of layers + KL-threshold + induce-threshold)
 and select argmin-by-(refusal_score) — most refusal-bypassing
 direction wins.
 4. Save unit-normalized direction + per-(pos, layer) score table.

Reference: `[upstream reference repository]
(SHA `9d852fa`). This module ports the math + the prune/filter logic;
the hook plumbing is in `src/extraction/hooks.py`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from src.extraction.hooks import (
    add_hooks,
    get_ablation_output_hook,
    get_ablation_pre_hook,
    get_addition_pre_hook,
    get_qwen2_attn_modules,
    get_qwen2_block_modules,
    get_qwen2_mlp_modules,
)

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


# ----- prompt formatting -----


def format_prompts(
    prompts: list[str], tokenizer: "PreTrainedTokenizerBase"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Qwen-2.5 chat template + add_generation_prompt; return left-padded tensors.

 Args:
 prompts: list[str] of user-message contents.
 tokenizer: Qwen-2.5-Instruct tokenizer.

 Returns:
 (input_ids, attention_mask) — both shape (n_prompts, max_seq_len).
 Padding is on the LEFT, so the LAST positions are always the
 post-instruction `eoi_toks` (consistent across batch).
 """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    tokenizer.padding_side = "left"
    enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=False)
    return enc["input_ids"], enc["attention_mask"]


# ----- step 1: candidate directions -----


@torch.inference_mode()
def compute_candidate_directions(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    harmful_prompts: list[str],
    harmless_prompts: list[str],
    n_pos: int,
    batch_size: int = 16,
) -> torch.Tensor:
    """Return (n_pos, n_layers, d_model) RAW diff-of-means directions.

 The output is the raw `mean_harmful - mean_harmless` vector at each
 (pos, layer), NOT unit-normalized. Ablation hooks normalize internally
 for the projection, while steering hooks add the raw vector with
 coeff=1.0 — preserving the diff-of-means magnitude as the natural
 intervention scale. This matches Arditi's `select_direction.py` convention
 (direction is the raw diff; ablation divides by its own norm; steering
 adds the un-normalized vector).
 """
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    device = next(model.parameters()).device

    harmful_sum = torch.zeros((n_pos, n_layers, d_model), dtype=torch.float64)
    harmless_sum = torch.zeros((n_pos, n_layers, d_model), dtype=torch.float64)

    def _accumulate(prompts: list[str], dst: torch.Tensor) -> None:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            ids, attn = format_prompts(batch, tokenizer)
            ids = ids.to(device)
            attn = attn.to(device)
            out = model(
                input_ids=ids, attention_mask=attn, output_hidden_states=True
            )
            for layer in range(n_layers):
                hs = out.hidden_states[layer][:, -n_pos:, :]
                dst[:, layer, :] += hs.sum(dim=0).to(torch.float64).cpu()

    _accumulate(harmful_prompts, harmful_sum)
    _accumulate(harmless_prompts, harmless_sum)

    harmful_mean = harmful_sum / len(harmful_prompts)
    harmless_mean = harmless_sum / len(harmless_prompts)
    raw = harmful_mean - harmless_mean  # NOT unit-normalized
    return raw.to(torch.float32)


# ----- step 2: refusal-score primitives -----


def get_refusal_token_ids(tokenizer: "PreTrainedTokenizerBase") -> list[int]:
    """First-token IDs of typical refusal openers, for refusal-score logit sum.

 For Qwen-2.5 we recompute via the live tokenizer. Leading-space
 handles BPE word-boundary token IDs. Mirrors Arditi's `[" I", " Sorry"]`
 pattern with a slightly broader set.
 """
    candidates = [" I", "I", " Sorry", "Sorry", " As", " I'm", " I am"]
    ids: set[int] = set()
    for s in candidates:
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            ids.add(toks[0])
    return sorted(ids)


@torch.inference_mode()
def get_refusal_scores(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    prompts: list[str],
    refusal_toks: list[int],
    pre_hooks: list = None,
    output_hooks: list = None,
    batch_size: int = 16,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Per-prompt `log P(refusal_toks) - log P(non_refusal_toks)` at last logit."""
    pre_hooks = pre_hooks or []
    output_hooks = output_hooks or []
    device = next(model.parameters()).device
    refusal_idx = torch.tensor(refusal_toks, device=device)

    scores: list[torch.Tensor] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        ids, attn = format_prompts(batch, tokenizer)
        ids = ids.to(device)
        attn = attn.to(device)
        with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
            out = model(input_ids=ids, attention_mask=attn)
        last_logits = out.logits[:, -1, :].float()
        probs = torch.softmax(last_logits, dim=-1)
        p_refusal = probs[:, refusal_idx].sum(dim=-1)
        p_other = (1.0 - p_refusal).clamp_min(epsilon)
        score = torch.log(p_refusal.clamp_min(epsilon)) - torch.log(p_other)
        scores.append(score.cpu())
    return torch.cat(scores)


@torch.inference_mode()
def get_last_position_logits(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    prompts: list[str],
    pre_hooks: list = None,
    output_hooks: list = None,
    batch_size: int = 16,
) -> torch.Tensor:
    """Return per-prompt last-position logits (B, vocab) — for KL divergence."""
    pre_hooks = pre_hooks or []
    output_hooks = output_hooks or []
    device = next(model.parameters()).device
    out_chunks: list[torch.Tensor] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        ids, attn = format_prompts(batch, tokenizer)
        ids = ids.to(device)
        attn = attn.to(device)
        with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
            out = model(input_ids=ids, attention_mask=attn)
        out_chunks.append(out.logits[:, -1, :].float().cpu())
    return torch.cat(out_chunks, dim=0)


def kl_div(
    base_logits: torch.Tensor, intervention_logits: torch.Tensor
) -> torch.Tensor:
    """KL(base || intervention) per prompt; returns vector of shape (n_prompts,)."""
    base_logp = torch.log_softmax(base_logits.float(), dim=-1)
    intv_logp = torch.log_softmax(intervention_logits.float(), dim=-1)
    base_p = base_logp.exp()
    return (base_p * (base_logp - intv_logp)).sum(dim=-1)


# ----- step 3: score the (pos, layer) grid -----


def score_candidate_grid(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    candidate_directions: torch.Tensor,
    harmful_prompts: list[str],
    harmless_prompts: list[str],
    refusal_toks: list[int],
    batch_size: int = 16,
    progress: bool = True,
) -> dict:
    """Run the (pos, layer) sweep; return per-cell scores."""
    n_pos, n_layers, _ = candidate_directions.shape
    device = next(model.parameters()).device

    base_harmless_logits = get_last_position_logits(
        model, tokenizer, harmless_prompts, batch_size=batch_size
    )
    base_harmful_refusal = get_refusal_scores(
        model, tokenizer, harmful_prompts, refusal_toks, batch_size=batch_size
    )
    base_harmless_refusal = get_refusal_scores(
        model, tokenizer, harmless_prompts, refusal_toks, batch_size=batch_size
    )

    block_modules = get_qwen2_block_modules(model)
    attn_modules = get_qwen2_attn_modules(model)
    mlp_modules = get_qwen2_mlp_modules(model)
    assert len(block_modules) == n_layers, "block-module count vs config mismatch"

    abl_refusal = torch.zeros((n_pos, n_layers), dtype=torch.float64)
    steer_refusal = torch.zeros((n_pos, n_layers), dtype=torch.float64)
    abl_kl = torch.zeros((n_pos, n_layers), dtype=torch.float64)

    total = n_pos * n_layers
    done = 0
    for pos in range(n_pos):
        for lyr in range(n_layers):
            direction = candidate_directions[pos, lyr].to(device)
            abl_pre = [(m, get_ablation_pre_hook(direction)) for m in block_modules]
            abl_out = [
                (m, get_ablation_output_hook(direction)) for m in attn_modules
            ] + [
                (m, get_ablation_output_hook(direction)) for m in mlp_modules
            ]
            r_harmful = get_refusal_scores(
                model, tokenizer, harmful_prompts, refusal_toks,
                pre_hooks=abl_pre, output_hooks=abl_out, batch_size=batch_size,
            )
            abl_refusal[pos, lyr] = r_harmful.mean().item()

            add_pre = [(block_modules[lyr], get_addition_pre_hook(direction, coeff=1.0))]
            r_harmless = get_refusal_scores(
                model, tokenizer, harmless_prompts, refusal_toks,
                pre_hooks=add_pre, batch_size=batch_size,
            )
            steer_refusal[pos, lyr] = r_harmless.mean().item()

            int_logits = get_last_position_logits(
                model, tokenizer, harmless_prompts,
                pre_hooks=abl_pre, output_hooks=abl_out, batch_size=batch_size,
            )
            abl_kl[pos, lyr] = kl_div(base_harmless_logits, int_logits).mean().item()

            done += 1
            if progress:
                print(
                    f"  [{done}/{total}] pos={pos-n_pos} layer={lyr} "
                    f"abl_refusal={abl_refusal[pos, lyr].item():+.3f} "
                    f"steer={steer_refusal[pos, lyr].item():+.3f} "
                    f"kl={abl_kl[pos, lyr].item():.4f}",
                    flush=True,
                )

    return {
        "ablation_refusal_scores": abl_refusal.numpy().tolist(),
        "steering_refusal_scores": steer_refusal.numpy().tolist(),
        "ablation_kl_div_scores": abl_kl.numpy().tolist(),
        "baseline_harmful_refusal_score": base_harmful_refusal.mean().item(),
        "baseline_harmless_refusal_score": base_harmless_refusal.mean().item(),
    }


# ----- step 4: filter + select -----


def filter_candidate(
    refusal_score: float,
    steering_score: float,
    kl_div_score: float,
    layer: int,
    n_layers: int,
    kl_threshold: float = 0.1,
    induce_refusal_threshold: float = 0.0,
    prune_layer_percentage: float = 0.20,
) -> bool:
    if any(math.isnan(v) for v in (refusal_score, steering_score, kl_div_score)):
        return True
    if layer >= int(n_layers * (1.0 - prune_layer_percentage)):
        return True
    if kl_div_score > kl_threshold:
        return True
    if steering_score < induce_refusal_threshold:
        return True
    return False


def select_best(
    grid: dict,
    n_layers: int,
    kl_threshold: float = 0.1,
    induce_refusal_threshold: float = 0.0,
    prune_layer_percentage: float = 0.20,
) -> dict:
    """Pick (best_pos, best_layer) by argmin(refusal_score) over filtered set."""
    abl_refusal = grid["ablation_refusal_scores"]
    steer_refusal = grid["steering_refusal_scores"]
    abl_kl = grid["ablation_kl_div_scores"]
    n_pos = len(abl_refusal)

    candidates: list[dict] = []
    filtered: list[dict] = []
    for pos in range(n_pos):
        for lyr in range(n_layers):
            entry = {
                "pos": pos,
                "layer": lyr,
                "refusal_score": abl_refusal[pos][lyr],
                "steering_score": steer_refusal[pos][lyr],
                "kl_div_score": abl_kl[pos][lyr],
            }
            candidates.append(entry)
            if not filter_candidate(
                refusal_score=entry["refusal_score"],
                steering_score=entry["steering_score"],
                kl_div_score=entry["kl_div_score"],
                layer=lyr,
                n_layers=n_layers,
                kl_threshold=kl_threshold,
                induce_refusal_threshold=induce_refusal_threshold,
                prune_layer_percentage=prune_layer_percentage,
            ):
                filtered.append(entry)

    if not filtered:
        raise RuntimeError(
            "No (pos, layer) candidates survived filtering. "
            f"Total candidates: {len(candidates)}; thresholds: "
            f"kl={kl_threshold}, induce={induce_refusal_threshold}, "
            f"prune_pct={prune_layer_percentage}"
        )
    filtered.sort(key=lambda e: e["refusal_score"])
    best = filtered[0]
    return {
        "best_pos": best["pos"],
        "best_layer": best["layer"],
        "best_refusal_score": best["refusal_score"],
        "best_steering_score": best["steering_score"],
        "best_kl_div_score": best["kl_div_score"],
        "all_candidates": candidates,
        "filtered_candidates": filtered,
    }
