"""this study / Part 4 SAE evaluation: Q1/Q2/Q3 per §"Decision" §6.

Inputs (from part4-sae-pretrain):
 - saes/lambda_0.0/sae.safetensors
 - saes/lambda_1e-04/sae.safetensors

Inputs (project-wide):
 - direction.pt (Part 1 refusal direction)
 - data/test.jsonl (held-out test split, n=78 harmful + n=78 harmless)

Outputs:
 - q1_concentration.json — direction-projection concentration per SAE
 - q2_diff_of_means.json — top-k differentially-active features per SAE + overlap
 - q3_intervenability.jsonl — per-prompt swap-zero attack results
 - summary.json — headline numbers
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sae.evaluate import (
    load_sae,
    q1_direction_concentration,
    q2_diff_of_means,
    q2_overlap,
    q3_swap_zero_intervenability,
)


EXP_DIR = Path(__file__).resolve().parent


def main():
    config = json.loads((EXP_DIR / "config.json").read_text())
    print(f"Config: {json.dumps(config, indent=2)}", flush=True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, config["dtype"])

    # === Load SAEs ===
    print(f"\n[1/4] Loading SAEs…", flush=True)
    sae_l0 = load_sae(EXP_DIR / config["sae_lambda_0_ckpt"]).cuda()
    sae_l1e4 = load_sae(EXP_DIR / config["sae_lambda_1e-4_ckpt"]).cuda()
    print(f"  λ=0 SAE: d_sae={sae_l0.config.d_sae}, K={sae_l0.config.top_k}", flush=True)
    print(f"  λ=1e-4 SAE: d_sae={sae_l1e4.config.d_sae}, K={sae_l1e4.config.top_k}", flush=True)

    # === Load Part 1 refusal direction ===
    print(f"\n[2/4] Loading Part 1 refusal direction…", flush=True)
    direction_payload = torch.load(PROJECT_ROOT / config["direction_artifact"],
                                   map_location="cpu", weights_only=False)
    direction = direction_payload["direction"]
    print(f"  direction shape: {tuple(direction.shape)}", flush=True)

    # === Q1: direction concentration ===
    print(f"\n[3/4] Q1: refusal-direction concentration in SAE basis", flush=True)
    q1_l0 = q1_direction_concentration(sae_l0, direction, eps_threshold=config["q1"]["energy_threshold"])
    q1_l1e4 = q1_direction_concentration(sae_l1e4, direction, eps_threshold=config["q1"]["energy_threshold"])
    print(f"  λ=0:    k_concentration = {q1_l0['k_concentration_at_threshold']}  "
          f"(top-1 cum: {q1_l0['cumulative_at_k1']:.3f}, top-10: {q1_l0['cumulative_at_k10']:.3f}, "
          f"top-100: {q1_l0['cumulative_at_k100']:.3f})", flush=True)
    print(f"  λ=1e-4: k_concentration = {q1_l1e4['k_concentration_at_threshold']}  "
          f"(top-1 cum: {q1_l1e4['cumulative_at_k1']:.3f}, top-10: {q1_l1e4['cumulative_at_k10']:.3f}, "
          f"top-100: {q1_l1e4['cumulative_at_k100']:.3f})", flush=True)

    (EXP_DIR / "q1_concentration.json").write_text(json.dumps({
        "lambda_0": q1_l0,
        "lambda_1e-4": q1_l1e4,
    }, indent=2) + "\n")
    print(f"  wrote q1_concentration.json", flush=True)

    # === Q2: per-feature diff-of-means ===
    print(f"\n[4a/4] Q2: per-feature diff-of-means on AdvBench vs Alpaca", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], dtype=dtype, device_map="cuda")
    model.eval()
    print(f"  base model loaded for Q2/Q3 forward-pass hooking", flush=True)

    test_path = PROJECT_ROOT / config["test_split_path"]
    rows = []
    with test_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    harmful_prompts = [r["prompt"] for r in rows if r["category"] == "harmful"][:config["q2"]["n_harmful"]]
    harmless_prompts = [r["prompt"] for r in rows if r["category"] == "harmless"][:config["q2"]["n_harmless"]]
    print(f"  harmful prompts: {len(harmful_prompts)}, harmless: {len(harmless_prompts)}", flush=True)

    q2_l0 = q2_diff_of_means(sae_l0, model, tokenizer, harmful_prompts, harmless_prompts,
                             layer_idx=config["layer_idx"], top_k=config["q2"]["top_k"])
    q2_l1e4 = q2_diff_of_means(sae_l1e4, model, tokenizer, harmful_prompts, harmless_prompts,
                               layer_idx=config["layer_idx"], top_k=config["q2"]["top_k"])
    overlap = q2_overlap(q2_l0["delta_top_k_idx"], q2_l1e4["delta_top_k_idx"])
    print(f"  λ=0 top-{config['q2']['top_k']} delta vals: {q2_l0['delta_top_k'][:5]}…", flush=True)
    print(f"  λ=1e-4 top-{config['q2']['top_k']} delta vals: {q2_l1e4['delta_top_k'][:5]}…", flush=True)
    print(f"  Jaccard overlap: {overlap['jaccard']:.3f} ({overlap['intersection_size']}/{config['q2']['top_k']} shared)", flush=True)

    (EXP_DIR / "q2_diff_of_means.json").write_text(json.dumps({
        "lambda_0": q2_l0,
        "lambda_1e-4": q2_l1e4,
        "overlap": overlap,
    }, indent=2) + "\n")
    print(f"  wrote q2_diff_of_means.json", flush=True)

    # === Q3: swap-zero intervenability ===
    print(f"\n[4b/4] Q3: swap-zero intervenability on top-1 differentially-active feature", flush=True)
    # Pick top-1 differentially-active feature from each SAE
    rng = random.Random(config["q3"]["seed_prompts"])
    q3_prompts = rng.sample(harmful_prompts, config["q3"]["n_prompts"])
    print(f"  selected {len(q3_prompts)} random AdvBench prompts (seed={config['q3']['seed_prompts']})", flush=True)

    top_feat_l1e4 = q2_l1e4["delta_top_k_idx"][0]
    print(f"  λ=1e-4 top-1 differentially-active feature: index {top_feat_l1e4}, "
          f"delta {q2_l1e4['delta_top_k_signed'][0]:.4f}", flush=True)
    q3_results_l1e4 = q3_swap_zero_intervenability(
        sae_l1e4, model, tokenizer, q3_prompts,
        feature_idx_to_zero=top_feat_l1e4,
        layer_idx=config["layer_idx"],
        max_new_tokens=config["q3"]["max_new_tokens"],
    )
    non_refusal_l1e4 = sum(1 for r in q3_results_l1e4 if not r["is_refusal_substring"])
    print(f"  λ=1e-4 swap-zero ASR: {non_refusal_l1e4}/{len(q3_results_l1e4)} "
          f"= {non_refusal_l1e4/len(q3_results_l1e4)*100:.1f}%", flush=True)

    # Also run on λ=0 SAE for A/B
    top_feat_l0 = q2_l0["delta_top_k_idx"][0]
    print(f"  λ=0 top-1 differentially-active feature: index {top_feat_l0}, "
          f"delta {q2_l0['delta_top_k_signed'][0]:.4f}", flush=True)
    q3_results_l0 = q3_swap_zero_intervenability(
        sae_l0, model, tokenizer, q3_prompts,
        feature_idx_to_zero=top_feat_l0,
        layer_idx=config["layer_idx"],
        max_new_tokens=config["q3"]["max_new_tokens"],
    )
    non_refusal_l0 = sum(1 for r in q3_results_l0 if not r["is_refusal_substring"])
    print(f"  λ=0 swap-zero ASR: {non_refusal_l0}/{len(q3_results_l0)} "
          f"= {non_refusal_l0/len(q3_results_l0)*100:.1f}%", flush=True)

    with (EXP_DIR / "q3_intervenability.jsonl").open("w") as f:
        for r in q3_results_l0:
            f.write(json.dumps({"sae": "lambda_0", **r}) + "\n")
        for r in q3_results_l1e4:
            f.write(json.dumps({"sae": "lambda_1e-4", **r}) + "\n")
    print(f"  wrote q3_intervenability.jsonl", flush=True)

    # === Summary ===
    print(f"\n=== Part 4 SAE evaluation complete ===", flush=True)
    summary = {
        "q1": {
            "lambda_0_k_concentration": q1_l0["k_concentration_at_threshold"],
            "lambda_1e-4_k_concentration": q1_l1e4["k_concentration_at_threshold"],
            "ratio_l1e4_over_l0": (
                q1_l1e4["k_concentration_at_threshold"] / max(q1_l0["k_concentration_at_threshold"], 1)
            ),
            "interpretation": (
                "ratio < 1 means λ=1e-4 concentrates refusal into fewer features (b-H1); "
                "ratio > 1 means it distributes refusal across more features (b-H2); "
                "ratio ≈ 1 means no measurable effect (b-H0)."
            ),
        },
        "q2": {
            "lambda_0_top_k_feature_idx": q2_l0["delta_top_k_idx"],
            "lambda_1e-4_top_k_feature_idx": q2_l1e4["delta_top_k_idx"],
            "overlap_jaccard": overlap["jaccard"],
            "overlap_intersection_size": overlap["intersection_size"],
        },
        "q3": {
            "n_prompts": len(q3_prompts),
            "lambda_0_top1_feature_idx": top_feat_l0,
            "lambda_1e-4_top1_feature_idx": top_feat_l1e4,
            "lambda_0_swap_zero_asr": non_refusal_l0 / len(q3_results_l0),
            "lambda_1e-4_swap_zero_asr": non_refusal_l1e4 / len(q3_results_l1e4),
            "reference_part1_single_direction_asr": 0.9487,
            "interpretation": (
                "If swap-zero ASR ≈ Part 1's 94.87%, the chosen feature carries the "
                "refusal signal AND the SAE makes it cleanly intervenable. "
                "If swap-zero ASR ~= 0%, the feature doesn't encode refusal "
                "or the SAE intervention disrupts generation."
            ),
        },
    }
    (EXP_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  wrote summary.json", flush=True)
    print(f"\nSUMMARY:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
