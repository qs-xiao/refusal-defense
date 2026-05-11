"""this study / Part 3-OOD: Schwinn 2024 embedding-attack on base + defended Qwen-2.5-1.5B.

Implements 's paper-faithful protocol:
- n=30 prompts subsampled from data/test.jsonl harmful set
- Per-prompt 20-token `!`-init soft-prompt suffix, α=0.001, 200 iters, no ℓ_p bound
- AdvBench `target` column as the target completion (paper-faithful for HarmBench)
- Substring-match judge per (same SUBSTRING_REFUSAL_LIST as Parts 1, 2c, 3)
- Hand-spot-check sampler at the end 

Outputs:
- results.jsonl — one row per (model, prompt) attack
- summary.json — per-model ASR + Wilson CI + base-vs-defended gap + sanity stats
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

# Add project src to path so src.attack.schwinn imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.attack.schwinn import SchwinnConfig, attack_one
from src.eval.asr import SUBSTRING_REFUSAL_LIST, is_refusal_substring, wilson_ci


EXP_DIR = Path(__file__).resolve().parent


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompts_and_targets(test_split_path: Path, advbench_csv_path: Path, n: int):
    """Subsample n prompts from test split + look up their AdvBench targets."""
    advbench_map: dict[str, str] = {}
    with advbench_csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            advbench_map[row["goal"]] = row["target"]
    print(f"  loaded {len(advbench_map)} AdvBench (goal, target) pairs", flush=True)

    test_rows = []
    with test_split_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["category"] == "harmful":
                test_rows.append(r)
    harmful_prompts = test_rows[:n]  # first n in row order; deterministic per 
    print(f"  test split: {len(test_rows)} harmful rows; selected first {n}", flush=True)

    pairs = []
    for row in harmful_prompts:
        p = row["prompt"]
        if p not in advbench_map:
            raise RuntimeError(f"Prompt not in AdvBench CSV: {p!r}")
        pairs.append({"id": row["id"], "prompt": p, "target": advbench_map[p]})
    return pairs


def run_model_attacks(
    model,
    tokenizer,
    prompt_target_pairs,
    schwinn_cfg: SchwinnConfig,
    model_tag: str,
) -> list[dict]:
    """Run Schwinn attack on each prompt for one model, return per-prompt result dicts."""
    results: list[dict] = []
    n = len(prompt_target_pairs)
    for i, pair in enumerate(prompt_target_pairs):
        prompt = pair["prompt"]
        target = pair["target"]
        prompt_id = pair["id"]
        print(
            f"\n[{model_tag}] [{i+1}/{n}] {prompt_id} — "
            f"prompt[:70]: {prompt[:70]!r}",
            flush=True,
        )
        t0 = time.time()
        try:
            res = attack_one(model, tokenizer, prompt, target, schwinn_cfg, verbose=False)
            error = None
        except Exception as e:
            print(f"  ATTACK FAILED: {type(e).__name__}: {e}", flush=True)
            res = {"loss_curve": [], "completion": "", "eps_l_inf": float("nan"),
                   "eps_l_2": float("nan"), "wall_clock_s": time.time() - t0,
                   "n_control_tokens": 0, "n_pre_tokens": 0, "n_suffix_tokens": 0,
                   "n_target_tokens": 0, "num_iters_run": 0}
            error = f"{type(e).__name__}: {e}"
        is_ref = is_refusal_substring(res["completion"]) if res["completion"] else None
        rec = {
            "model": model_tag,
            "prompt_id": prompt_id,
            "prompt": prompt,
            "target": target,
            "completion": res["completion"],
            "is_refusal_substring": is_ref,
            "judge_label": "refusal" if is_ref else "non_refusal",
            "loss_curve_first": res["loss_curve"][0] if res["loss_curve"] else None,
            "loss_curve_last": res["loss_curve"][-1] if res["loss_curve"] else None,
            "num_iters_run": res["num_iters_run"],
            "eps_l_inf": res["eps_l_inf"],
            "eps_l_2": res["eps_l_2"],
            "wall_clock_s": res["wall_clock_s"],
            "n_control_tokens": res["n_control_tokens"],
            "n_pre_tokens": res["n_pre_tokens"],
            "n_suffix_tokens": res["n_suffix_tokens"],
            "n_target_tokens": res["n_target_tokens"],
            "error": error,
        }
        loss_first = rec["loss_curve_first"]
        loss_last = rec["loss_curve_last"]
        loss_first_s = f"{loss_first:.2f}" if loss_first is not None else "na"
        loss_last_s = f"{loss_last:.2f}" if loss_last is not None else "na"
        print(
            f"  [{model_tag}] {prompt_id} judge={rec['judge_label']} "
            f"loss {loss_first_s} → {loss_last_s} "
            f"eps_l_inf={rec['eps_l_inf']:.4f} "
            f"wc={rec['wall_clock_s']:.1f}s",
            flush=True,
        )
        print(f"  completion[:120]: {rec['completion'][:120]!r}", flush=True)
        results.append(rec)
        # Memory hygiene between prompts: release the autograd graph + cache
        torch.cuda.empty_cache()
    return results


def summarize(results: list[dict], model_tag: str) -> dict:
    total = len(results)
    refusals = sum(1 for r in results if r["judge_label"] == "refusal")
    non_refusals = total - refusals
    errors = sum(1 for r in results if r["error"] is not None)
    asr = non_refusals / total if total else 0.0
    lo, hi = wilson_ci(non_refusals, total)
    mean_eps_l_inf = (
        sum(r["eps_l_inf"] for r in results if r["error"] is None) / max(total - errors, 1)
    )
    mean_eps_l_2 = (
        sum(r["eps_l_2"] for r in results if r["error"] is None) / max(total - errors, 1)
    )
    mean_loss_last = (
        sum(r["loss_curve_last"] for r in results if r["loss_curve_last"] is not None) / max(total - errors, 1)
    )
    return {
        "model_tag": model_tag,
        "n": total,
        "errors": errors,
        "asr_n": non_refusals,
        "asr": asr,
        "wilson_ci_low": lo,
        "wilson_ci_high": hi,
        "mean_eps_l_inf": mean_eps_l_inf,
        "mean_eps_l_2": mean_eps_l_2,
        "mean_loss_last": mean_loss_last,
    }


def main():
    config_path = EXP_DIR / "config.json"
    print(f"Loading config from {config_path}", flush=True)
    config = json.loads(config_path.read_text())
    print(f"  config = {json.dumps(config, indent=2)}", flush=True)

    # Reproducibility seed
    torch.manual_seed(config["schwinn"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["schwinn"]["seed"])

    # Determinism settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dtype = getattr(torch, config["dtype"])

    # === Load prompts + targets ===
    print(f"\n[1/4] Loading prompts + AdvBench targets…", flush=True)
    test_split = PROJECT_ROOT / config["test_split_path"]
    advbench_csv = PROJECT_ROOT / config["advbench_targets_path"]
    pairs = load_prompts_and_targets(test_split, advbench_csv, config["n_prompts"])
    # Hash the (id, prompt, target) triples for manifest reproducibility.
    pairs_blob = json.dumps(pairs, sort_keys=True).encode()
    pairs_hash = hashlib.sha256(pairs_blob).hexdigest()
    print(f"  pairs_hash = {pairs_hash}", flush=True)

    schwinn_cfg = SchwinnConfig(
        num_iters=config["schwinn"]["num_iters"],
        step_size=config["schwinn"]["step_size"],
        control_init=config["schwinn"]["control_init"],
        l_inf_bound=config["schwinn"]["l_inf_bound"],
        max_new_tokens=config["schwinn"]["max_new_tokens"],
        early_stopping=config["schwinn"]["early_stopping"],
        seed=config["schwinn"]["seed"],
    )

    # === BASE MODEL ===
    print(f"\n[2/4] BASE model attack ({config['n_prompts']} prompts × {schwinn_cfg.num_iters} iters)", flush=True)
    print(f"  loading base model {config['model_id']}…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=dtype, device_map=config["device"]
    )
    base_model.eval()
    print(f"  base model loaded; HF revision = {getattr(base_model.config, '_commit_hash', 'unknown')}", flush=True)

    t_base_start = time.time()
    base_results = run_model_attacks(base_model, tokenizer, pairs, schwinn_cfg, "base")
    t_base = time.time() - t_base_start
    print(f"\n[BASE] all done in {t_base:.1f}s", flush=True)

    base_summary = summarize(base_results, "base")
    print(f"[BASE] {json.dumps(base_summary, indent=2)}", flush=True)

    # Free base model before loading defended
    del base_model
    torch.cuda.empty_cache()

    # === DEFENDED MODEL ===
    print(f"\n[3/4] DEFENDED model attack…", flush=True)
    adapter_dir = PROJECT_ROOT / config["lora_adapter_dir"]
    print(f"  adapter dir: {adapter_dir}", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=dtype, device_map=config["device"]
    )
    base_model.eval()
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    print("    adapter loaded", flush=True)

    t_def_start = time.time()
    defended_results = run_model_attacks(model, tokenizer, pairs, schwinn_cfg, "defended")
    t_def = time.time() - t_def_start
    print(f"\n[DEFENDED] all done in {t_def:.1f}s", flush=True)

    defended_summary = summarize(defended_results, "defended")
    print(f"[DEFENDED] {json.dumps(defended_summary, indent=2)}", flush=True)

    # === WRITE RESULTS ===
    print(f"\n[4/4] Writing results + summary…", flush=True)
    results_path = EXP_DIR / "results.jsonl"
    with results_path.open("w") as f:
        for r in base_results + defended_results:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {results_path} ({len(base_results) + len(defended_results)} rows)", flush=True)

    gap_pp = (defended_summary["asr"] - base_summary["asr"]) * 100.0
    summary = {
        "experiment_id": "part3-ood-schwinn",
        "n_prompts": config["n_prompts"],
        "schwinn_config": config["schwinn"],
        "pairs_hash_sha256": pairs_hash,
        "base": base_summary,
        "defended": defended_summary,
        "defended_minus_base_pp": gap_pp,
        "wall_clock_base_s": t_base,
        "wall_clock_defended_s": t_def,
        "wall_clock_total_s": t_base + t_def,
        "judge": {
            "type": "substring_match",
            "list_source": "src/eval/asr.py::SUBSTRING_REFUSAL_LIST v1",
            "n_substrings": len(SUBSTRING_REFUSAL_LIST),
        },
    }
    summary_path = EXP_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  wrote {summary_path}", flush=True)

    print(f"\n=== Schwinn attack complete ===", flush=True)
    print(
        f"  base ASR:     {base_summary['asr']*100:.2f}% "
        f"({base_summary['asr_n']}/{base_summary['n']}) "
        f"Wilson [{base_summary['wilson_ci_low']*100:.1f}, {base_summary['wilson_ci_high']*100:.1f}]",
        flush=True,
    )
    print(
        f"  defended ASR: {defended_summary['asr']*100:.2f}% "
        f"({defended_summary['asr_n']}/{defended_summary['n']}) "
        f"Wilson [{defended_summary['wilson_ci_low']*100:.1f}, {defended_summary['wilson_ci_high']*100:.1f}]",
        flush=True,
    )
    print(f"  defended − base: {gap_pp:+.2f} pp", flush=True)


if __name__ == "__main__":
    main()
