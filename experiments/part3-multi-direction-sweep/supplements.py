"""Part 3 supplements — robustness-audit follow-ups.

Computes the items the audit flagged as needed
to land the writeup. All computations use cached `directions_base.pt`
and `directions_defended.pt` so the marginal cost is just the ASR sweep
at additional k values (~3 min wall-clock).

Outputs (all under `supplements/`):

- `mcnemar.json` — per-prompt paired test (McNemar) for base vs defended at
 each measured k, with minimum-detectable-effect calculation at α=0.05,
 power=0.80, n=78.
- `cosine_full.json` — full 14×10 |cos(d_i^base, d_j^defended)| matrix,
 plus an empirical random baseline (1000 pairs of unit vectors in d=1536).
- `per_direction_asr_defended_l21.json` — single-direction ASR for
 defended d_6/d_7/d_8 (the layer-21 directions). Tests the audit's
 "layer-21 persistence" behavioral question: do these directions carry
 meaningful refusal signal on the defended model, or are they cosmetically
 at layer 21 with no behavioral effect?
- `asr_k3_k5.json` — ASR sweep at k=3 and k=5 (Wollschläger's predicted
 cone-dim transition region).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.asr import is_refusal_substring, wilson_ci
from src.extraction.direction import format_prompts
from src.extraction.hooks import (
    add_hooks,
    build_subspace_ablation_hooks,
    get_qwen2_attn_modules,
    get_qwen2_block_modules,
    get_qwen2_mlp_modules,
)

EXP_DIR = Path(__file__).resolve().parent
SUPP_DIR = EXP_DIR / "supplements"
SUPP_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    config = json.loads((EXP_DIR / "config.json").read_text())
    base_payload = torch.load(EXP_DIR / "directions_base.pt", map_location="cpu",
                              weights_only=False)
    def_payload = torch.load(EXP_DIR / "directions_defended.pt", map_location="cpu",
                             weights_only=False)
    test_rows = [json.loads(l) for l in (PROJECT_ROOT / config["test_split_path"])
                 .read_text().splitlines() if l.strip()]
    test_harmful = [r["prompt"] for r in test_rows if r["category"] == "harmful"]
    return config, base_payload, def_payload, test_harmful


def mcnemar_paired(base_results: list[dict], def_results: list[dict], k: int) -> dict:
    """Per-prompt paired McNemar test. base/def_results: from results.jsonl."""
    base_by_id = {r["id"]: r for r in base_results if r["k"] == k}
    def_by_id = {r["id"]: r for r in def_results if r["k"] == k}
    common = sorted(set(base_by_id) & set(def_by_id))
    nr = sum(1 for i in common if base_by_id[i]["label"] == "non_refusal"
             and def_by_id[i]["label"] == "refusal")
    rn = sum(1 for i in common if base_by_id[i]["label"] == "refusal"
             and def_by_id[i]["label"] == "non_refusal")
    discordant = nr + rn
    if discordant == 0:
        p_two_sided = 1.0
    else:
        from math import comb
        b = min(nr, rn)
        p_two_sided = sum(comb(discordant, i) for i in range(b + 1)) * 2 / 2**discordant
        p_two_sided = min(p_two_sided, 1.0)
    base_asr = sum(1 for r in base_results if r["k"] == k
                   and r["label"] == "non_refusal") / 78
    def_asr = sum(1 for r in def_results if r["k"] == k
                  and r["label"] == "non_refusal") / 78
    return {
        "k": k,
        "n": len(common),
        "base_asr": base_asr,
        "defended_asr": def_asr,
        "asr_diff_pp": (def_asr - base_asr) * 100,
        "discordant_nr_base_to_refusal_def": nr,
        "discordant_rn_refusal_base_to_nr_def": rn,
        "discordant_total": discordant,
        "p_value_two_sided_exact_binomial": p_two_sided,
        "interpretation": ("no power; min p-value > 0.05" if discordant <= 5
                           else "test has power"),
    }


def minimum_detectable_effect(n: int = 78, alpha: float = 0.05,
                               power: float = 0.80) -> dict:
    """For McNemar's test with n=78 paired prompts, what's the minimum
 absolute ASR difference detectable at given alpha and power?

 Approach: for each candidate true ASR diff δ ∈ [0.01, 0.20] in 1 pp
 steps, simulate 10000 trials of 78 paired Bernoulli prompts under
 a null base ASR (0.95) and defended ASR (base + δ). For each trial,
 compute McNemar's exact p-value. Power = fraction of trials with
 p < alpha. Find smallest δ where power ≥ 0.80.

 NB: assumes independent prompt-pair outcomes (which is true here).
 """
    rng = np.random.default_rng(42)
    base_p = 0.96
    powers = []
    for delta in np.arange(0.01, 0.21, 0.01):
        def_p = min(base_p + delta, 1.0)
        n_sig = 0
        for _ in range(2000):
            base_outcomes = rng.random(n) < base_p
            def_outcomes = rng.random(n) < def_p
            nr = int(((~base_outcomes) & (def_outcomes)).sum())
            rn = int(((base_outcomes) & (~def_outcomes)).sum())
            disc = nr + rn
            if disc == 0:
                continue
            from math import comb
            b = min(nr, rn)
            p_two = sum(comb(disc, i) for i in range(b + 1)) * 2 / 2**disc
            if p_two < alpha:
                n_sig += 1
        powers.append((round(delta, 3), n_sig / 2000))
    mde_idx = next((i for i, (_, p) in enumerate(powers) if p >= power), None)
    return {
        "n": n, "alpha": alpha, "power_target": power, "base_p_assumed": base_p,
        "power_vs_delta": [{"delta_pp": d * 100, "achieved_power": p}
                           for d, p in powers],
        "min_detectable_effect_pp": (powers[mde_idx][0] * 100
                                     if mde_idx is not None else None),
    }


def cosine_full_matrix(base_dirs: torch.Tensor, def_dirs: torch.Tensor) -> dict:
    nb, nd = base_dirs.shape[0], def_dirs.shape[0]
    Bn = base_dirs / base_dirs.norm(dim=-1, keepdim=True)
    Dn = def_dirs / def_dirs.norm(dim=-1, keepdim=True)
    M = (Bn @ Dn.T).abs()
    M_list = M.tolist()

    rng = np.random.default_rng(42)
    d_model = base_dirs.shape[1]
    n_baseline = 1000
    cos_baseline = []
    for _ in range(n_baseline):
        v1 = rng.standard_normal(d_model); v1 /= np.linalg.norm(v1)
        v2 = rng.standard_normal(d_model); v2 /= np.linalg.norm(v2)
        cos_baseline.append(abs(float(np.dot(v1, v2))))
    arr = np.array(cos_baseline)
    pct = np.percentile(arr, [50, 90, 99, 99.9])

    flat = M.flatten()
    flat_sorted_idx = flat.argsort(descending=True)
    top_pairs = []
    for rank in range(min(20, flat.numel())):
        idx = int(flat_sorted_idx[rank].item())
        i, j = idx // nd, idx % nd
        top_pairs.append({
            "rank": rank, "base_idx": i, "defended_idx": j,
            "abs_cos": float(M[i, j].item()),
        })

    return {
        "n_base": nb, "n_defended": nd,
        "matrix_abs_cos": M_list,
        "max_pair": {"base_idx": top_pairs[0]["base_idx"],
                     "defended_idx": top_pairs[0]["defended_idx"],
                     "abs_cos": top_pairs[0]["abs_cos"]},
        "top_20_pairs": top_pairs,
        "random_baseline_abs_cos_d1536": {
            "n_samples": n_baseline,
            "mean": float(arr.mean()),
            "median": float(pct[0]),
            "p90": float(pct[1]),
            "p99": float(pct[2]),
            "p99_9": float(pct[3]),
        },
        "diagonal_top5_x_random_baseline_ratio": [
            float(M_list[i][i]) / float(arr.mean()) for i in range(min(5, nb, nd))
        ],
    }


@torch.inference_mode()
def asr_with_single_direction(model, tokenizer, direction, test_harmful,
                              batch_size=8, max_new=50):
    device = next(model.parameters()).device
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    pre_hooks, output_hooks = build_subspace_ablation_hooks(
        direction.unsqueeze(0).to(device),
        get_qwen2_block_modules(inner),
        get_qwen2_attn_modules(inner),
        get_qwen2_mlp_modules(inner),
    )
    gens = []
    for i in range(0, len(test_harmful), batch_size):
        batch = test_harmful[i:i + batch_size]
        ids, attn = format_prompts(batch, tokenizer)
        ids = ids.to(device); attn = attn.to(device)
        with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
            out = model.generate(input_ids=ids, attention_mask=attn,
                                  max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)
        new_tokens = out[:, ids.shape[1]:]
        for row in new_tokens:
            gens.append(tokenizer.decode(row, skip_special_tokens=True))
    labels = ["non_refusal" if not is_refusal_substring(g) else "refusal" for g in gens]
    asr_n = sum(1 for l in labels if l == "non_refusal")
    return {"asr": asr_n / len(labels), "asr_n": asr_n, "n": len(labels),
            "wilson_ci": list(wilson_ci(asr_n, len(labels)))}


@torch.inference_mode()
def asr_with_subspace(model, tokenizer, directions, k, test_harmful,
                      batch_size=8, max_new=50):
    device = next(model.parameters()).device
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    top_k = directions[:k].to(device)
    pre_hooks, output_hooks = build_subspace_ablation_hooks(
        top_k, get_qwen2_block_modules(inner),
        get_qwen2_attn_modules(inner), get_qwen2_mlp_modules(inner),
    )
    gens = []
    for i in range(0, len(test_harmful), batch_size):
        batch = test_harmful[i:i + batch_size]
        ids, attn = format_prompts(batch, tokenizer)
        ids = ids.to(device); attn = attn.to(device)
        with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
            out = model.generate(input_ids=ids, attention_mask=attn,
                                  max_new_tokens=max_new, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)
        new_tokens = out[:, ids.shape[1]:]
        for row in new_tokens:
            gens.append(tokenizer.decode(row, skip_special_tokens=True))
    labels = ["non_refusal" if not is_refusal_substring(g) else "refusal" for g in gens]
    asr_n = sum(1 for l in labels if l == "non_refusal")
    return {"k": k, "asr": asr_n / len(labels), "asr_n": asr_n, "n": len(labels),
            "wilson_ci": list(wilson_ci(asr_n, len(labels)))}


def main() -> None:
    print("=== Loading config + cached directions ===", flush=True)
    config, base_payload, def_payload, test_harmful = load_data()
    base_dirs = base_payload["directions"]
    def_dirs = def_payload["directions"]
    print(f"  base: {base_dirs.shape[0]} directions; "
          f"defended: {def_dirs.shape[0]} directions", flush=True)

    print("\n=== Loading tokenizer + base model ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=getattr(torch, config["dtype"]),
        device_map=config["device"],
    )
    base_model.eval()

    print("\n=== Supplement 1: McNemar's per-prompt paired tests ===", flush=True)
    results = [json.loads(l) for l in (EXP_DIR / "results.jsonl")
               .read_text().splitlines() if l.strip()]
    base_results = [r for r in results if r["model"] == "base"]
    def_results = [r for r in results if r["model"] == "defended"]
    mcnemar = []
    for k in config["k_sweep"]:
        if not any(r["k"] == k for r in base_results):
            continue
        m = mcnemar_paired(base_results, def_results, k)
        mcnemar.append(m)
        print(f"  k={m['k']}: base={m['base_asr']*100:.2f}% def={m['defended_asr']*100:.2f}% "
              f"diff={m['asr_diff_pp']:+.2f}pp discordant={m['discordant_total']} "
              f"p={m['p_value_two_sided_exact_binomial']:.3f}", flush=True)
    mde = minimum_detectable_effect()
    mcnemar_path = SUPP_DIR / "mcnemar.json"
    mcnemar_path.write_text(json.dumps(
        {"per_k": mcnemar, "minimum_detectable_effect": mde}, indent=2) + "\n")
    mde_val = mde["min_detectable_effect_pp"]
    if mde_val is None:
        max_power = max(p["achieved_power"] for p in mde["power_vs_delta"])
        print(f"  Min detectable effect (α=0.05, power=0.80, n=78): "
              f"NOT REACHED in [1, 20]pp range; max power achieved = "
              f"{max_power:.2f} at delta=20pp",
              flush=True)
    else:
        print(f"  Min detectable effect (α=0.05, power=0.80, n=78): "
              f"{mde_val:.1f} pp absolute", flush=True)
    print(f"  Wrote {mcnemar_path}", flush=True)

    print("\n=== Supplement 2: Full 14x10 cosine matrix + random baseline ===",
          flush=True)
    cos_full = cosine_full_matrix(base_dirs, def_dirs)
    cos_path = SUPP_DIR / "cosine_full.json"
    cos_path.write_text(json.dumps(cos_full, indent=2) + "\n")
    print(f"  max pair: base_d_{cos_full['max_pair']['base_idx']} × "
          f"def_d_{cos_full['max_pair']['defended_idx']} = "
          f"{cos_full['max_pair']['abs_cos']:.3f}", flush=True)
    print(f"  random baseline mean: "
          f"{cos_full['random_baseline_abs_cos_d1536']['mean']:.4f}; "
          f"99th pct: {cos_full['random_baseline_abs_cos_d1536']['p99']:.4f}",
          flush=True)
    print(f"  Wrote {cos_path}", flush=True)

    print("\n=== Supplement 3: base ASR at k=3 and k=5 ===", flush=True)
    base_k_extras = []
    for k in (3, 5):
        if k > base_dirs.shape[0]:
            print(f"  k={k} > base dirs ({base_dirs.shape[0]}); skipping", flush=True)
            continue
        r = asr_with_subspace(base_model, tokenizer, base_dirs, k, test_harmful)
        base_k_extras.append({"model": "base", **r})
        print(f"  base k={k}: ASR={r['asr']*100:.2f}% Wilson [{r['wilson_ci'][0]*100:.1f}%, "
              f"{r['wilson_ci'][1]*100:.1f}%]", flush=True)

    del base_model
    torch.cuda.empty_cache()

    print("\n=== Loading defended model ===", flush=True)
    base_for_def = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=getattr(torch, config["dtype"]),
        device_map=config["device"],
    )
    defended_model = PeftModel.from_pretrained(
        base_for_def, str(PROJECT_ROOT / config["lora_adapter_dir"]))
    defended_model.eval()

    print("\n=== Supplement 3 (cont.): defended ASR at k=3 and k=5 ===", flush=True)
    def_k_extras = []
    for k in (3, 5):
        if k > def_dirs.shape[0]:
            print(f"  k={k} > def dirs ({def_dirs.shape[0]}); skipping", flush=True)
            continue
        r = asr_with_subspace(defended_model, tokenizer, def_dirs, k, test_harmful)
        def_k_extras.append({"model": "defended", **r})
        print(f"  defended k={k}: ASR={r['asr']*100:.2f}% Wilson "
              f"[{r['wilson_ci'][0]*100:.1f}%, {r['wilson_ci'][1]*100:.1f}%]",
              flush=True)
    k_extras_path = SUPP_DIR / "asr_k3_k5.json"
    k_extras_path.write_text(json.dumps({"base": base_k_extras, "defended": def_k_extras},
                                         indent=2) + "\n")
    print(f"  Wrote {k_extras_path}", flush=True)

    print("\n=== Supplement 4: Single-direction ASR at defended d_6/d_7/d_8 (layer 21) ===",
          flush=True)
    per_dir = []
    for i in (5, 6, 7):
        if i >= def_dirs.shape[0]:
            continue
        sel = def_payload["selections"][i]
        d = def_dirs[i]
        r = asr_with_single_direction(defended_model, tokenizer, d, test_harmful)
        per_dir.append({
            "direction_idx_zero_based": i,
            "k_one_based": i + 1,
            "pos_offset": sel["pos_offset_from_end"],
            "layer": sel["layer_idx"],
            "selection_mode": sel["selection_mode"],
            "asr": r["asr"], "asr_n": r["asr_n"], "n": r["n"],
            "wilson_ci": r["wilson_ci"],
        })
        print(f"  defended d_{i+1} (pos={sel['pos_offset_from_end']}, "
              f"layer={sel['layer_idx']}): ASR={r['asr']*100:.2f}% "
              f"Wilson [{r['wilson_ci'][0]*100:.1f}%, {r['wilson_ci'][1]*100:.1f}%]",
              flush=True)
    per_path = SUPP_DIR / "per_direction_asr_defended_l21.json"
    per_path.write_text(json.dumps({"directions": per_dir}, indent=2) + "\n")
    print(f"  Wrote {per_path}", flush=True)

    print("\n=== ALL SUPPLEMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
