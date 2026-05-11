"""TopK SAE training with optional Miller orthogonality regularization.

Reads activations from a `.safetensors` file (produced by
`src.sae.extract_activations`) and trains a TopK SAE per 
§"Decision":

- Loss = normalized recon + λ · ‖tril(D⊤D, diagonal=-1)‖²_F
- Penalty evaluated on n_active=1024 randomly-sampled feature columns per step.
- Optimizer: AdamW, lr=5e-4 (calibrate at smoke).
- Batch size: 256 activation vectors per step.
- Single pass over the activation corpus.

Logs per-step recon + ortho + dead-feature-fraction; saves the final
SAE checkpoint + a summary.json with run-level metrics.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.sae.topk import (
    TopKSAE,
    TopKSAEConfig,
    normalized_recon_loss,
    orthogonality_penalty,
)


@torch.no_grad()
def compute_dead_feature_fraction(sae: TopKSAE, acts: torch.Tensor, batch_size: int = 512) -> float:
    """Fraction of SAE features that never fire on the eval set.

 Per Miller §6 / Figure 8 — dead features grow with λ; we track this
 to confirm the penalty's effect.
 """
    d_sae = sae.config.d_sae
    fired = torch.zeros(d_sae, dtype=torch.bool, device=sae.W_dec.device)
    for i in range(0, len(acts), batch_size):
        x = acts[i : i + batch_size].to(sae.W_dec.device, dtype=sae.W_dec.dtype)
        z = sae.encode(x)
        fired |= (z != 0).any(dim=0)
    return float((~fired).sum().item()) / d_sae


def train_one_sae(
    activations_path: Path,
    out_dir: Path,
    *,
    d_model: int = 1536,
    d_sae: int = 16384,
    top_k: int = 20,
    lambda_ortho: float = 0.0,
    n_active_ortho: int = 1024,
    batch_size: int = 256,
    lr: float = 5e-4,
    epochs: int = 1,
    seed: int = 42,
    log_interval: int = 100,
    eval_interval: int = 1000,
    eval_n: int = 4096,
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Train one TopK SAE.

 Returns a summary dict written to out_dir/summary.json + saves the
 SAE checkpoint at out_dir/sae.safetensors.
 """
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"\n=== TopK SAE training (λ_ortho={lambda_ortho}) ===", flush=True)
    print(f"  loading activations from {activations_path}…", flush=True)
    t_load = time.time()
    acts_dict = load_file(str(activations_path))
    acts = acts_dict["activations"]  # (N, d_model)
    n_total, d_act = acts.shape
    if d_act != d_model:
        raise RuntimeError(f"d_model mismatch: activations have d={d_act}, expected {d_model}")
    print(f"  loaded {n_total} activations × {d_model} dim in {time.time()-t_load:.1f}s", flush=True)

    # Shuffle for stochastic training
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))
    acts = acts[perm]
    # Hold out a fixed eval slice
    eval_slice = acts[:eval_n]
    train_slice = acts[eval_n:]
    print(f"  train: {len(train_slice)} | eval: {len(eval_slice)}", flush=True)

    cfg = TopKSAEConfig(d_model=d_model, d_sae=d_sae, top_k=top_k, dtype=dtype)
    sae = TopKSAE(cfg).cuda()
    n_params = sum(p.numel() for p in sae.parameters())
    print(f"  SAE built: d_sae={d_sae}, K={top_k}, params={n_params:,}, "
          f"size at bf16 ≈ {n_params * 2 / 1e6:.1f} MB", flush=True)

    optimizer = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)
    seed_gen = torch.Generator(device="cuda").manual_seed(seed)

    log_records: list[dict] = []
    t_start = time.time()
    step = 0
    n_steps = (len(train_slice) // batch_size) * epochs
    print(f"  total training steps: {n_steps} (batch_size={batch_size}, epochs={epochs})", flush=True)

    for epoch in range(epochs):
        for batch_start in range(0, len(train_slice) - batch_size + 1, batch_size):
            step += 1
            x = train_slice[batch_start : batch_start + batch_size].cuda().to(dtype)
            recon, z = sae(x)
            recon_loss = normalized_recon_loss(recon, x)
            if lambda_ortho > 0:
                ortho = orthogonality_penalty(sae.W_dec, n_active=n_active_ortho, seed_gen=seed_gen)
                loss = recon_loss + lambda_ortho * ortho
            else:
                ortho = torch.tensor(0.0, device="cuda")
                loss = recon_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % log_interval == 0 or step == 1:
                ortho_term_val = (lambda_ortho * ortho).item() if lambda_ortho > 0 else 0.0
                ortho_term_frac = ortho_term_val / max(loss.item(), 1e-9)
                rec = {
                    "step": step,
                    "epoch": epoch,
                    "recon_loss": recon_loss.item(),
                    "ortho_loss": ortho.item() if lambda_ortho > 0 else 0.0,
                    "lambda_ortho_x_ortho_loss": ortho_term_val,
                    "ortho_term_fraction_of_total": ortho_term_frac,
                    "total_loss": loss.item(),
                }
                log_records.append(rec)
                print(
                    f"  [step {step:5d}/{n_steps}] recon={recon_loss.item():.4f} "
                    f"ortho={ortho.item():.4f} λ·ortho={ortho_term_val:.4f} "
                    f"(λ·ortho/total={ortho_term_frac*100:.1f}%) total={loss.item():.4f}",
                    flush=True,
                )
            if step % eval_interval == 0:
                with torch.no_grad():
                    # Eval-set recon loss
                    eval_recon_losses = []
                    for ev_start in range(0, len(eval_slice), batch_size):
                        x_ev = eval_slice[ev_start : ev_start + batch_size].cuda().to(dtype)
                        recon_ev, _ = sae(x_ev)
                        eval_recon_losses.append(normalized_recon_loss(recon_ev, x_ev).item())
                    eval_recon_mean = sum(eval_recon_losses) / len(eval_recon_losses)
                    dead_frac = compute_dead_feature_fraction(sae, eval_slice)
                    print(
                        f"    eval recon (n={len(eval_slice)}): {eval_recon_mean:.4f}  |  "
                        f"dead features: {dead_frac*100:.1f}%",
                        flush=True,
                    )

    t_train = time.time() - t_start
    print(f"\n  training done in {t_train:.1f}s ({n_steps} steps, {n_steps/t_train:.1f} steps/s)",
          flush=True)

    # Final evaluation
    with torch.no_grad():
        eval_recon_losses = []
        for ev_start in range(0, len(eval_slice), batch_size):
            x_ev = eval_slice[ev_start : ev_start + batch_size].cuda().to(dtype)
            recon_ev, _ = sae(x_ev)
            eval_recon_losses.append(normalized_recon_loss(recon_ev, x_ev).item())
        final_eval_recon = sum(eval_recon_losses) / len(eval_recon_losses)
        final_dead_frac = compute_dead_feature_fraction(sae, eval_slice)
        # Full orthogonality penalty (not subsampled) on the final decoder.
        final_ortho_full = orthogonality_penalty(sae.W_dec, n_active=None).item()

    print(f"  FINAL: eval_recon={final_eval_recon:.4f}, dead={final_dead_frac*100:.1f}%, "
          f"full_ortho={final_ortho_full:.4f}", flush=True)

    # Save checkpoint + log + summary
    ckpt_path = out_dir / "sae.safetensors"
    save_file(
        {
            "W_enc": sae.W_enc.detach().cpu().contiguous(),
            "W_dec": sae.W_dec.detach().cpu().contiguous(),
            "b_dec": sae.b_dec.detach().cpu().contiguous(),
        },
        str(ckpt_path),
    )
    print(f"  saved SAE to {ckpt_path}", flush=True)

    (out_dir / "log.jsonl").write_text("\n".join(json.dumps(r) for r in log_records) + "\n")
    summary = {
        "config": {
            "d_model": d_model, "d_sae": d_sae, "top_k": top_k,
            "lambda_ortho": lambda_ortho, "n_active_ortho": n_active_ortho,
            "batch_size": batch_size, "lr": lr, "epochs": epochs,
            "seed": seed, "dtype": str(dtype),
        },
        "n_steps": n_steps,
        "n_params": n_params,
        "train_wall_clock_s": t_train,
        "final_eval_recon_loss": final_eval_recon,
        "final_dead_feature_frac": final_dead_frac,
        "final_full_ortho_penalty": final_ortho_full,
        "ckpt_path": str(ckpt_path),
        "log_path": str(out_dir / "log.jsonl"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  summary at {out_dir / 'summary.json'}", flush=True)
    return summary


def main():
    """Train two SAEs (λ=0 and λ=1e-4) on the same activation cache.

 Driven by a config.json file in the calling experiment directory:
 {
 "activations_path": "experiments/<dir>/activations.safetensors",
 "d_model": 1536, "d_sae": 16384, "top_k": 20,
 "lambda_orthos": [0.0, 1e-4],
 "batch_size": 256, "lr": 5e-4, "epochs": 1, "seed": 42,
 "out_dir_per_lambda": "saes/lambda_{lambda}"
 }
 """
    import sys

    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "config.json")
    print(f"Loading config from {config_path}", flush=True)
    config = json.loads(config_path.read_text())
    activations_path = Path(config["activations_path"])
    summaries: list[dict] = []
    for lam in config["lambda_orthos"]:
        out_dir = Path(config["out_dir_per_lambda"].format(lambda_=str(lam)))
        s = train_one_sae(
            activations_path,
            out_dir,
            d_model=config.get("d_model", 1536),
            d_sae=config.get("d_sae", 16384),
            top_k=config.get("top_k", 20),
            lambda_ortho=lam,
            n_active_ortho=config.get("n_active_ortho", 1024),
            batch_size=config.get("batch_size", 256),
            lr=config.get("lr", 5e-4),
            epochs=config.get("epochs", 1),
            seed=config.get("seed", 42),
            log_interval=config.get("log_interval", 100),
            eval_interval=config.get("eval_interval", 1000),
        )
        summaries.append(s)
    out_summary = config.get("global_summary_path", "summary_all.json")
    Path(out_summary).write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"\nAll SAEs trained. Global summary: {out_summary}", flush=True)


if __name__ == "__main__":
    main()
