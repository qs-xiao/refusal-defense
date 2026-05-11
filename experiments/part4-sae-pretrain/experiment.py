"""this study / Part 4 SAE pre-training: extract activations + train two SAEs.

Pipeline:
 1. Pre-extract L21 residual-stream activations from FineWeb-Edu + AdvBench
 + Alpaca to `activations.safetensors` (one-time cost; ~8 GB on disk).
 2. Train TopK SAE at λ=0 (baseline).
 3. Train TopK SAE at λ=1e-4 (Miller-strongest).

Both SAEs share the same activation cache, same shuffle seed, same
hyperparameters except λ — clean A/B per §"Decision" §2.

Outputs:
 - activations.safetensors (the shared cache)
 - saes/lambda_0.0/sae.safetensors + log.jsonl + summary.json
 - saes/lambda_0.0001/sae.safetensors + log.jsonl + summary.json
 - summary_all_saes.json (global comparison)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sae.extract_activations import extract_activations_for_texts, load_fineweb_edu_sample
from src.sae.train import train_one_sae


EXP_DIR = Path(__file__).resolve().parent


def main():
    config = json.loads((EXP_DIR / "config.json").read_text())
    print(f"Loaded config:\n{json.dumps(config, indent=2)}", flush=True)

    # Determinism
    torch.manual_seed(config["sae"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["sae"]["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, config["dtype"])

    activations_path = EXP_DIR / config["extract"]["activations_out_path"]

    # === Stage 1: extract activations (only if not already cached) ===
    if activations_path.exists():
        print(f"\n[1/3] activations cache exists at {activations_path} — skipping extraction", flush=True)
    else:
        print(f"\n[1/3] Extracting L{config['extract']['layer_idx']} activations…", flush=True)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from safetensors.torch import save_file

        model_id = config["model_id"]
        print(f"  loading {model_id}…", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cuda")
        model.eval()
        print(f"  HF revision = {getattr(model.config, '_commit_hash', 'unknown')}", flush=True)

        # FineWeb-Edu corpus
        texts: list[str] = []
        n_fw = config["extract"]["n_fineweb_edu"]
        if n_fw > 0:
            print(f"  loading {n_fw} FineWeb-Edu examples…", flush=True)
            texts.extend(load_fineweb_edu_sample(n_fw))
            print(f"    fineweb total: {len(texts)}", flush=True)

        # AdvBench train (harmful only) + Alpaca train (harmless only)
        train_path = config["extract"]["advbench_train_path"]
        with Path(PROJECT_ROOT / train_path).open() as f:
            rows = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rows.append(r)
        harmful = [r["prompt"] for r in rows if r["category"] == "harmful"]
        harmless = [r["prompt"] for r in rows if r["category"] == "harmless"]
        print(f"  loaded train split: {len(harmful)} harmful + {len(harmless)} harmless", flush=True)
        texts.extend(harmful)
        texts.extend(harmless)

        print(f"  TOTAL texts to extract: {len(texts)}", flush=True)
        t0 = time.time()
        acts = extract_activations_for_texts(
            model, tokenizer, texts,
            layer_idx=config["extract"]["layer_idx"],
            max_length=config["extract"]["max_length"],
            batch_size=config["extract"]["batch_size"],
            use_chat_template=config["extract"]["use_chat_template"],
            last_tokens_only=config["extract"]["last_tokens_only"],
        )
        t_extract = time.time() - t0
        print(f"  extraction complete: {acts.shape} in {t_extract:.1f}s", flush=True)
        print(f"  saving to {activations_path}…", flush=True)
        save_file({"activations": acts.contiguous()}, str(activations_path))
        print(f"  saved.", flush=True)

        # Free model
        del model
        torch.cuda.empty_cache()

    # === Stage 2 + 3: train both SAEs ===
    print(f"\n[2/3] Training SAEs (lambdas: {config['sae']['lambda_orthos']})", flush=True)
    summaries: list[dict] = []
    for lam in config["sae"]["lambda_orthos"]:
        # Use scientific-notation-safe directory name
        if lam == 0:
            lam_tag = "0.0"
        else:
            lam_tag = f"{lam:.0e}"  # e.g. "1e-04"
        out_dir = EXP_DIR / "saes" / f"lambda_{lam_tag}"
        s = train_one_sae(
            activations_path=activations_path,
            out_dir=out_dir,
            d_model=config["sae"]["d_model"],
            d_sae=config["sae"]["d_sae"],
            top_k=config["sae"]["top_k"],
            lambda_ortho=lam,
            n_active_ortho=config["sae"]["n_active_ortho"],
            batch_size=config["sae"]["batch_size"],
            lr=config["sae"]["lr"],
            epochs=config["sae"]["epochs"],
            seed=config["sae"]["seed"],
            log_interval=config["sae"]["log_interval"],
            eval_interval=config["sae"]["eval_interval"],
            dtype=dtype,
        )
        s["lambda_ortho"] = lam
        s["lambda_tag"] = lam_tag
        summaries.append(s)

    # === Stage 4: global summary ===
    print(f"\n[3/3] Writing global summary…", flush=True)
    global_summary_path = EXP_DIR / config["sae"]["global_summary_path"]
    global_summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"  global summary at {global_summary_path}", flush=True)

    # Headline log
    print(f"\n=== Part 4 SAE pre-training complete ===", flush=True)
    for s in summaries:
        lam_repr = "0.0" if s["lambda_ortho"] == 0 else f"{s['lambda_ortho']:.0e}"
        print(
            f"  λ={lam_repr}  |  "
            f"final eval recon: {s['final_eval_recon_loss']:.4f}  |  "
            f"dead frac: {s['final_dead_feature_frac']*100:.1f}%  |  "
            f"full ortho: {s['final_full_ortho_penalty']:.4f}  |  "
            f"train wall-clock: {s['train_wall_clock_s']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
