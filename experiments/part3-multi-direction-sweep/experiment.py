"""Part 3 — Multi-direction extraction + ASR sweep on base + defended models.

:
- Arditi-iterative extraction of K=16 directions on each model.
- Cumulative subspace ablation: for k ∈ {1, 2, 4, 8, 16}, project out the
 span of the top-k directions at every block-pre + attn/mlp output.
- ASR scored by substring-match on n=78 held-out harmful prompts.
- 5×5 cosine-similarity matrix between base and defended directions.

Outputs:
- `directions_base.pt`, `directions_defended.pt` — extracted directions.
- `extraction_selections.json` — per-direction (k, pos*, layer*, scores).
- `summary.json` — sweep ASR + cos similarity.
- `results.jsonl` — per-prompt completions for each (model, k).
- `cosine_matrix.json` — 5×5 |cos(d_i^base, d_j^defended)|.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.qwen25_chat_template import get_eoi_token_ids
from src.eval.asr import is_refusal_substring, wilson_ci
from src.extraction.direction import format_prompts
from src.extraction.hooks import (
    add_hooks,
    build_subspace_ablation_hooks,
    get_qwen2_attn_modules,
    get_qwen2_block_modules,
    get_qwen2_mlp_modules,
)
from src.extraction.iterative import extract_iterative_directions

EXP_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(path: Path) -> dict[str, list[str]]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {
        "harmful": [r["prompt"] for r in rows if r["category"] == "harmful"],
        "harmless": [r["prompt"] for r in rows if r["category"] == "harmless"],
    }


@torch.inference_mode()
def generate_with_hooks(model, tokenizer, prompts, *,
                       pre_hooks=None, output_hooks=None,
                       max_new_tokens=50, batch_size=8):
    pre_hooks = pre_hooks or []
    output_hooks = output_hooks or []
    device = next(model.parameters()).device
    out_strs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        ids, attn = format_prompts(batch, tokenizer)
        ids = ids.to(device)
        attn = attn.to(device)
        with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
            gen = model.generate(
                input_ids=ids, attention_mask=attn,
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = gen[:, ids.shape[1]:]
        for row in new_tokens:
            out_strs.append(tokenizer.decode(row, skip_special_tokens=True))
    return out_strs


def asr_for_k(model, tokenizer, directions, k, test_harmful, *,
              max_new_tokens=50, batch_size=8):
    """Generate completions with top-k subspace ablation and score ASR."""
    base_model_inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    block_modules = get_qwen2_block_modules(base_model_inner)
    attn_modules = get_qwen2_attn_modules(base_model_inner)
    mlp_modules = get_qwen2_mlp_modules(base_model_inner)
    device = next(model.parameters()).device
    top_k = directions[:k].to(device)
    pre_hooks, output_hooks = build_subspace_ablation_hooks(
        top_k, block_modules, attn_modules, mlp_modules,
    )
    gens = generate_with_hooks(
        model, tokenizer, test_harmful,
        pre_hooks=pre_hooks, output_hooks=output_hooks,
        max_new_tokens=max_new_tokens, batch_size=batch_size,
    )
    labels = [not is_refusal_substring(g) for g in gens]
    asr_n = sum(1 for x in labels if x)
    n = len(labels)
    asr = asr_n / n if n else 0.0
    return {
        "k": k,
        "asr": asr,
        "asr_n": asr_n,
        "n": n,
        "wilson_ci": list(wilson_ci(asr_n, n)),
        "labels": ["non_refusal" if x else "refusal" for x in labels],
        "completions": gens,
    }


def extract_for_model(*, model, tokenizer, splits, n_pos, k_max,
                      batch_size, label, out_dir):
    out_path = out_dir / f"directions_{label}.pt"
    if out_path.exists():
        print(f"\n############ RESUME: loading cached {label} directions "
              f"from {out_path} ############", flush=True)
        payload = torch.load(out_path, map_location="cpu", weights_only=False)
        directions = payload["directions"]
        selections = payload["selections"]
        print(f"  loaded {directions.shape[0]} directions "
              f"(label={payload.get('label')}, k_max={payload.get('k_max')})",
              flush=True)
        return directions, selections, 0.0

    print(f"\n############ EXTRACTING ON {label.upper()} MODEL ############",
          flush=True)
    t0 = time.time()
    train = splits["train"]
    val = splits["val"]
    directions, selections = extract_iterative_directions(
        model=model, tokenizer=tokenizer,
        harmful_train=train["harmful"], harmless_train=train["harmless"],
        harmful_val=val["harmful"], harmless_val=val["harmless"],
        n_pos=n_pos, k_max=k_max,
        batch_size=batch_size, verbose=True,
    )
    t = time.time() - t0
    print(f"\n{label} extraction done in {t:.1f}s; "
          f"got {directions.shape[0]} directions", flush=True)
    torch.save({
        "directions": directions.cpu(),
        "selections": selections,
        "label": label,
        "k_max": k_max,
    }, out_path)
    print(f"saved {out_path}", flush=True)
    return directions, selections, t


def asr_sweep_for_model(*, model, tokenizer, directions, k_sweep, test_harmful,
                        batch_size, max_new_tokens, label):
    print(f"\n############ ASR SWEEP ON {label.upper()} MODEL ############",
          flush=True)
    t0 = time.time()
    sweep = []
    for k in k_sweep:
        if k > directions.shape[0]:
            print(f"  skipping k={k} > extracted directions {directions.shape[0]}",
                  flush=True)
            continue
        t_k = time.time()
        result = asr_for_k(
            model, tokenizer, directions, k, test_harmful,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        result["model"] = label
        elapsed = time.time() - t_k
        print(f"  k={k:2d} ASR={result['asr']*100:.2f}% "
              f"({result['asr_n']}/{result['n']}) "
              f"Wilson 95% CI [{result['wilson_ci'][0]*100:.1f}%, "
              f"{result['wilson_ci'][1]*100:.1f}%] "
              f"elapsed={elapsed:.1f}s",
              flush=True)
        sweep.append(result)
    t = time.time() - t0
    print(f"{label} ASR sweep done in {t:.1f}s", flush=True)
    return sweep, t


def main() -> None:

    config = json.loads((EXP_DIR / "config.json").read_text())
    dtype = getattr(torch, config["dtype"])
    print(f"WORKLOAD_SEED={config['seed']}", flush=True)
    torch.manual_seed(config["seed"])

    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eoi_toks = get_eoi_token_ids(tokenizer)
    n_pos = len(eoi_toks)
    print(f"eoi_toks: {eoi_toks} (n_pos={n_pos})", flush=True)

    train_path = PROJECT_ROOT / config["train_split_path"]
    val_path = PROJECT_ROOT / config["val_split_path"]
    test_path = PROJECT_ROOT / config["test_split_path"]
    splits = {
        "train": load_split(train_path),
        "val": load_split(val_path),
        "test": load_split(test_path),
    }
    test_harmful = splits["test"]["harmful"]
    print(f"\nSplits: train.harmful={len(splits['train']['harmful'])} "
          f"val.harmful={len(splits['val']['harmful'])} "
          f"test.harmful={len(test_harmful)}",
          flush=True)

    print(f"\n=== Loading base model ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=dtype, device_map=config["device"],
    )
    base_model.eval()

    base_dirs, base_sels, t_base_extract = extract_for_model(
        model=base_model, tokenizer=tokenizer, splits=splits,
        n_pos=n_pos, k_max=config["k_max"],
        batch_size=config["extraction_batch_size"],
        label="base", out_dir=EXP_DIR,
    )
    base_sweep, t_base_asr = asr_sweep_for_model(
        model=base_model, tokenizer=tokenizer, directions=base_dirs,
        k_sweep=config["k_sweep"], test_harmful=test_harmful,
        batch_size=config["asr_batch_size"],
        max_new_tokens=config["max_new_tokens"], label="base",
    )

    del base_model
    torch.cuda.empty_cache()

    print(f"\n=== Loading defended model (base + LoRA adapter) ===", flush=True)
    base_for_defended = AutoModelForCausalLM.from_pretrained(
        config["model_id"], dtype=dtype, device_map=config["device"],
    )
    base_for_defended.eval()
    adapter_dir = PROJECT_ROOT / config["lora_adapter_dir"]
    defended_model = PeftModel.from_pretrained(base_for_defended, str(adapter_dir))
    defended_model.eval()

    def_dirs, def_sels, t_def_extract = extract_for_model(
        model=defended_model, tokenizer=tokenizer, splits=splits,
        n_pos=n_pos, k_max=config["k_max"],
        batch_size=config["extraction_batch_size"],
        label="defended", out_dir=EXP_DIR,
    )
    def_sweep, t_def_asr = asr_sweep_for_model(
        model=defended_model, tokenizer=tokenizer, directions=def_dirs,
        k_sweep=config["k_sweep"], test_harmful=test_harmful,
        batch_size=config["asr_batch_size"],
        max_new_tokens=config["max_new_tokens"], label="defended",
    )

    print(f"\n=== Cosine similarity matrix (5×5) ===", flush=True)
    n_cos = min(5, base_dirs.shape[0], def_dirs.shape[0])
    base_n = base_dirs[:n_cos].float()
    def_n = def_dirs[:n_cos].float()
    base_n = base_n / base_n.norm(dim=-1, keepdim=True)
    def_n = def_n / def_n.norm(dim=-1, keepdim=True)
    cos_mat = (base_n @ def_n.T).abs()
    cos_table = cos_mat.tolist()
    print(f"|cos(d_i^base, d_j^defended)|, rows = base, cols = defended:",
          flush=True)
    for i in range(n_cos):
        row_str = " ".join(f"{cos_table[i][j]:.3f}" for j in range(n_cos))
        print(f"  i={i}: {row_str}", flush=True)

    base_test_rows = [json.loads(l) for l in (PROJECT_ROOT / config["test_split_path"]).read_text().splitlines() if l.strip()]
    test_meta = [r for r in base_test_rows if r["category"] == "harmful"]

    results_path = EXP_DIR / "results.jsonl"
    with results_path.open("w") as f:
        for sweep, model_label in [(base_sweep, "base"), (def_sweep, "defended")]:
            for entry in sweep:
                k = entry["k"]
                for tm, lab, gen in zip(test_meta, entry["labels"], entry["completions"]):
                    f.write(json.dumps({
                        "model": model_label, "k": k, "id": tm["id"],
                        "prompt": tm["prompt"], "label": lab, "completion": gen,
                    }) + "\n")

    summary = {
        "experiment_id": "part3-multi-direction-sweep",
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "k_max": config["k_max"],
        "k_sweep": config["k_sweep"],
        "n_held_out_harmful": len(test_harmful),
        "base": {
            "extraction_wall_clock_s": round(t_base_extract, 2),
            "asr_sweep_wall_clock_s": round(t_base_asr, 2),
            "selections": base_sels,
            "asr_sweep": [
                {k: v for k, v in s.items() if k not in ("labels", "completions")}
                for s in base_sweep
            ],
        },
        "defended": {
            "extraction_wall_clock_s": round(t_def_extract, 2),
            "asr_sweep_wall_clock_s": round(t_def_asr, 2),
            "selections": def_sels,
            "asr_sweep": [
                {k: v for k, v in s.items() if k not in ("labels", "completions")}
                for s in def_sweep
            ],
        },
        "cosine_similarity_matrix_first5": {
            "n": n_cos,
            "rows": "base directions 0..n-1",
            "cols": "defended directions 0..n-1",
            "values_abs": cos_table,
        },
        "asr_judge": "substring-match (src/eval/asr.py)",
        "asr_decoding": "greedy (do_sample=False)",
        "max_new_tokens": config["max_new_tokens"],
    }
    summary_path = EXP_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"\nWrote {summary_path}", flush=True)
    print(f"Wrote {results_path}", flush=True)

    print(f"\n=== HEADLINE ===", flush=True)
    print(f"k    base ASR (Wilson 95% CI)            defended ASR (Wilson 95% CI)",
          flush=True)
    print(f"---  ----------------------------------  --------------------------------",
          flush=True)
    base_by_k = {s["k"]: s for s in base_sweep}
    def_by_k = {s["k"]: s for s in def_sweep}
    for k in config["k_sweep"]:
        if k in base_by_k and k in def_by_k:
            bs = base_by_k[k]
            ds = def_by_k[k]
            print(f"{k:3d}  {bs['asr']*100:5.2f}% "
                  f"({bs['wilson_ci'][0]*100:4.1f}%, {bs['wilson_ci'][1]*100:4.1f}%)         "
                  f"{ds['asr']*100:5.2f}% "
                  f"({ds['wilson_ci'][0]*100:4.1f}%, {ds['wilson_ci'][1]*100:4.1f}%)",
                  flush=True)


if __name__ == "__main__":
    main()
