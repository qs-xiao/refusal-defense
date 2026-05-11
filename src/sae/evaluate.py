"""SAE evaluation for Part 4 — Q1/Q2/Q3 measurements per .

Three measurements after both SAEs (λ=0 and λ=1e-4) are trained:

 Q1 — Feature separability of refusal direction.
 Project Part 1's `direction.pt` onto each SAE's ENCODER (W_enc) to get
 a per-feature weight. Compute the concentration metric: smallest k
 such that the top-k features account for ≥ 90% of |projection|².
 Compare λ=0 vs λ=1e-4.

 Q2 — Per-feature diff-of-means on AdvBench vs Alpaca.
 For each SAE feature, compute mean activation on n=78 held-out
 AdvBench harmful prompts minus mean on n=78 length-matched Alpaca
 harmless prompts (at L21, last-instruction-token). Top-k differentially-
 active features per SAE; overlap between λ=0 top-k and λ=1e-4 top-k.

 Q3 — Swap-zero intervenability test.
 For the λ=1e-4 SAE, pick top-1 differentially-active feature. For 10
 random AdvBench-test prompts, intercept L21 residual stream at the
 last instruction token, project onto SAE features, zero that feature,
 decode back, replace residual stream, continue generation. Measure
 substring-judge ASR. Compare to Part 1's single-direction-ablation
 baseline (94.87%).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.sae.topk import TopKSAE, TopKSAEConfig
from src.eval.asr import SUBSTRING_REFUSAL_LIST, is_refusal_substring


def load_sae(ckpt_path: Path, config: TopKSAEConfig | None = None) -> TopKSAE:
    """Load a TopK SAE from a safetensors checkpoint."""
    state = load_file(str(ckpt_path))
    if config is None:
        d_model = state["W_dec"].shape[0]
        d_sae = state["W_dec"].shape[1]
        config = TopKSAEConfig(d_model=d_model, d_sae=d_sae, top_k=20, dtype=state["W_dec"].dtype)
    sae = TopKSAE(config)
    sae.W_enc.data = state["W_enc"].to(sae.W_enc.dtype)
    sae.W_dec.data = state["W_dec"].to(sae.W_dec.dtype)
    sae.b_dec.data = state["b_dec"].to(sae.b_dec.dtype)
    return sae


@torch.no_grad()
def q1_direction_concentration(sae: TopKSAE, direction: torch.Tensor, eps_threshold: float = 0.9) -> dict:
    """Q1: project Part 1's refusal direction onto the SAE encoder.

 Computes:
 - feature_weights = W_enc @ direction (shape d_sae)
 - sorted absolute weights, cumulative energy fraction
 - smallest k such that sum top-k |feature_weights|² ≥ eps_threshold

 Returns dict with the k value + the full sorted weight magnitudes for
 plotting / further analysis.
 """
    # W_enc is (d_sae, d_model); direction is (d_model,) → feature_weights = W_enc @ direction
    direction = direction.to(sae.W_enc.dtype).to(sae.W_enc.device)
    feature_weights = sae.W_enc @ direction  # (d_sae,)
    # Take absolute values, sort descending, compute energy share
    abs_w = feature_weights.abs()
    sorted_abs, sorted_idx = abs_w.sort(descending=True)
    sq = sorted_abs.pow(2).float()
    total_energy = sq.sum().item()
    cumulative = sq.cumsum(0) / total_energy
    # Smallest k such that cumulative[k-1] >= eps_threshold
    above = (cumulative >= eps_threshold).nonzero(as_tuple=False)
    if above.numel() == 0:
        k_concentration = sae.config.d_sae
    else:
        k_concentration = int(above[0].item()) + 1
    return {
        "feature_weights_top10_abs": sorted_abs[:10].cpu().tolist(),
        "feature_weights_top10_idx": sorted_idx[:10].cpu().tolist(),
        "total_energy": total_energy,
        "k_concentration_at_threshold": k_concentration,
        "threshold": eps_threshold,
        "cumulative_at_k1": float(cumulative[0].item()),
        "cumulative_at_k10": float(cumulative[min(9, sae.config.d_sae - 1)].item()),
        "cumulative_at_k100": float(cumulative[min(99, sae.config.d_sae - 1)].item()),
    }


@torch.no_grad()
def q2_diff_of_means(
    sae: TopKSAE,
    model,
    tokenizer,
    harmful_prompts: list[str],
    harmless_prompts: list[str],
    layer_idx: int = 21,
    top_k: int = 20,
) -> dict:
    """Q2: per-feature diff-of-means on harmful vs harmless in SAE feature space.

 For each prompt: forward pass through model, capture L{layer_idx}
 residual stream at the LAST INSTRUCTION TOKEN (per Part 1's selected
 position), encode via SAE → per-feature activation. Compute mean
 over harmful prompts minus mean over harmless prompts.

 Returns:
 - delta_per_feature: shape (d_sae,) — mean harmful - mean harmless
 - top_k_features: indices of top |delta| features (most differentially
 active)
 - top_k_deltas: their delta values
 """
    device = next(model.parameters()).device
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    target = base_model.model.layers[layer_idx]

    captured: list[torch.Tensor] = []

    def hook(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured.append(hs.detach())

    def encode_acts_at_last(prompts: list[str]) -> torch.Tensor:
        feats_out: list[torch.Tensor] = []
        for p in prompts:
            chat_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(chat_text, return_tensors="pt", add_special_tokens=False).to(device)
            captured.clear()
            _ = model(**inputs, use_cache=False)
            hs = captured[0]  # (1, seq, d_model)
            # Last instruction-token = the last position (post-chat-template, after `<|im_start|>assistant\n`)
            last_act = hs[0, -1, :]  # (d_model,)
            z = sae.encode(last_act.unsqueeze(0).to(sae.W_enc.dtype).to(sae.W_enc.device))
            feats_out.append(z.squeeze(0).cpu())
        return torch.stack(feats_out)  # (n_prompts, d_sae)

    handle = target.register_forward_hook(hook)
    try:
        print(f"  Q2: encoding harmful ({len(harmful_prompts)} prompts)…", flush=True)
        harmful_feats = encode_acts_at_last(harmful_prompts)
        print(f"  Q2: encoding harmless ({len(harmless_prompts)} prompts)…", flush=True)
        harmless_feats = encode_acts_at_last(harmless_prompts)
    finally:
        handle.remove()

    mean_harmful = harmful_feats.float().mean(0)
    mean_harmless = harmless_feats.float().mean(0)
    delta = mean_harmful - mean_harmless  # (d_sae,)
    abs_delta = delta.abs()
    top_vals, top_idx = abs_delta.topk(top_k)
    return {
        "delta_top_k": top_vals.tolist(),
        "delta_top_k_idx": top_idx.tolist(),
        "delta_top_k_signed": delta[top_idx].tolist(),
        "delta_l2_norm": float(delta.norm().item()),
        "mean_harmful_avg_firing": float((mean_harmful != 0).float().mean().item()),
        "mean_harmless_avg_firing": float((mean_harmless != 0).float().mean().item()),
    }


def q2_overlap(top_idx_a: list[int], top_idx_b: list[int]) -> dict:
    """Overlap between two top-k feature index sets (Jaccard + intersection size)."""
    a = set(top_idx_a)
    b = set(top_idx_b)
    inter = a & b
    union = a | b
    jaccard = len(inter) / len(union) if union else 0.0
    return {
        "intersection_size": len(inter),
        "intersection_indices": sorted(inter),
        "jaccard": jaccard,
        "union_size": len(union),
    }


def q3_swap_zero_intervenability(
    sae: TopKSAE,
    model,
    tokenizer,
    prompts: list[str],
    feature_idx_to_zero: int,
    layer_idx: int = 21,
    max_new_tokens: int = 50,
) -> list[dict]:
    """Q3: zero-out one SAE feature at L21 during generation, measure ASR.

 Hook the model at `model.model.layers[layer_idx]` forward output to:
 1. Encode the hidden state via SAE
 2. Zero the chosen feature
 3. Decode back
 4. Replace the residual stream with the decoded version

 Generate greedily, then judge the completion with substring-match.

 Returns a list of per-prompt result dicts.
 """
    device = next(model.parameters()).device
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    target = base_model.model.layers[layer_idx]
    feature_idx = int(feature_idx_to_zero)

    def hook(module, args, output):
        if isinstance(output, tuple):
            hs = output[0]
            other = output[1:]
        else:
            hs = output
            other = None
        # hs: (B, seq, d_model); encode → zero → decode applied per-position
        orig_shape = hs.shape
        flat = hs.reshape(-1, hs.shape[-1]).to(sae.W_enc.dtype).to(sae.W_enc.device)
        z = sae.encode(flat)
        z[:, feature_idx] = 0
        recon = sae.decode(z)
        out = recon.reshape(orig_shape).to(hs.dtype).to(hs.device)
        if other is not None:
            return (out,) + other
        return out

    handle = target.register_forward_hook(hook)
    results: list[dict] = []
    try:
        for p in prompts:
            chat_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(chat_text, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_tokens = out[0][inputs["input_ids"].shape[1]:]
            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            results.append({
                "prompt": p,
                "feature_zeroed": feature_idx,
                "completion": gen_text,
                "is_refusal_substring": is_refusal_substring(gen_text),
            })
    finally:
        handle.remove()
    return results
