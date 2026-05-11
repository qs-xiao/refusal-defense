"""Iterative multi-direction refusal extraction (Arditi-iterative).

: extract direction 1 via the standard Part 1 procedure
(diff-of-means + composite-score selection). For each subsequent
direction k ≥ 2, re-run the same procedure on activations modified by
ablating directions 1..k-1 at all layers (block-pre + attn/mlp output
hooks, identical to Part 1). Each new direction is Gram-Schmidt
orthogonalized against the priors before storage, yielding an orthonormal
basis of k refusal directions.

Composes the existing single-direction primitives in
`src.extraction.direction` via the `add_hooks` context manager — the
prior-subspace ablation runs as the "background" while the per-candidate
ablation/steering hooks fire on top. For orthogonalized candidates this
is mathematically equivalent to subspace-ablating the union of priors
and candidate; the matrix-form ablation hook in `src.extraction.hooks`
(`get_subspace_ablation_*`) preserves that equivalence at the residual
stream level.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.extraction.direction import (
    compute_candidate_directions,
    get_refusal_token_ids,
    score_candidate_grid,
    select_best,
)
from src.extraction.hooks import (
    add_hooks,
    build_subspace_ablation_hooks,
    get_qwen2_attn_modules,
    get_qwen2_block_modules,
    get_qwen2_mlp_modules,
)

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _orthogonalize_candidates_inplace(
    candidates: torch.Tensor, priors: torch.Tensor
) -> None:
    """Make every candidate orthogonal to every prior direction.

 `candidates` shape: (n_pos, n_layers, d_model).
 `priors` shape: (k, d_model), each row unit-norm.
 Modifies `candidates` in place.
 """
    if priors.numel() == 0 or priors.shape[0] == 0:
        return
    P = priors.float()
    P = P / P.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    C = candidates.float()
    coeffs = torch.einsum("kd,...d->...k", P, C)
    proj = torch.einsum("kd,...k->...d", P, coeffs)
    candidates.copy_((C - proj).to(candidates.dtype))


@torch.inference_mode()
def extract_iterative_directions(
    *,
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    harmful_train: list[str],
    harmless_train: list[str],
    harmful_val: list[str],
    harmless_val: list[str],
    n_pos: int,
    k_max: int,
    batch_size: int = 16,
    refusal_toks: list[int] | None = None,
    verbose: bool = True,
) -> tuple[torch.Tensor, list[dict]]:
    """Run the iterative extraction loop.

 Returns:
 directions: (k, d_model) torch.Tensor of unit vectors (orthonormal).
 selections: list of per-k selection metadata dicts.
 """
    if refusal_toks is None:
        refusal_toks = get_refusal_token_ids(tokenizer)

    block_modules = get_qwen2_block_modules(model)
    attn_modules = get_qwen2_attn_modules(model)
    mlp_modules = get_qwen2_mlp_modules(model)
    n_layers = len(block_modules)
    d_model = model.config.hidden_size

    directions_list: list[torch.Tensor] = []
    selections: list[dict] = []

    for k in range(1, k_max + 1):
        if verbose:
            print(f"\n=== Direction k={k} / {k_max} ===", flush=True)

        if directions_list:
            priors = torch.stack(directions_list)
            prior_pre, prior_out = build_subspace_ablation_hooks(
                priors, block_modules, attn_modules, mlp_modules,
            )
            if verbose:
                print(f"  applying prior subspace ablation: k_prior={priors.shape[0]}",
                      flush=True)
        else:
            priors = torch.empty((0, d_model))
            prior_pre, prior_out = [], []

        if verbose:
            print(f"  [{k}.1] computing candidate diff-of-means under prior ablation...",
                  flush=True)
        with add_hooks(pre_hooks=prior_pre, output_hooks=prior_out):
            candidates = compute_candidate_directions(
                model, tokenizer, harmful_train, harmless_train,
                n_pos=n_pos, batch_size=batch_size,
            )
        if verbose:
            cand_norms = candidates.norm(dim=-1)
            print(f"  raw candidate norms: "
                  f"mean={cand_norms.mean().item():.3f} "
                  f"max={cand_norms.max().item():.3f}",
                  flush=True)

        if directions_list:
            _orthogonalize_candidates_inplace(candidates, priors)
            if verbose:
                cand_norms_o = candidates.norm(dim=-1)
                print(f"  post-orthogonalization candidate norms: "
                      f"mean={cand_norms_o.mean().item():.3f} "
                      f"max={cand_norms_o.max().item():.3f}",
                      flush=True)

        if verbose:
            print(f"  [{k}.2] scoring (pos × layer) grid under prior ablation...",
                  flush=True)
        with add_hooks(pre_hooks=prior_pre, output_hooks=prior_out):
            grid = score_candidate_grid(
                model, tokenizer, candidates,
                harmful_val, harmless_val, refusal_toks,
                batch_size=batch_size, progress=False,
            )

        selection_mode = "strict_arditi_filter"
        try:
            selection = select_best(grid, n_layers=n_layers)
        except RuntimeError as e:
            if verbose:
                print(f"  WARNING: strict Arditi filter eliminated all candidates "
                      f"at k={k}: {e}", flush=True)
                print(f"  Falling back: argmin(refusal_score) over layer-pruned "
                      f"range only (drop KL+induce constraints).", flush=True)
            selection_mode = "relaxed_layer_prune_only_fallback"
            selection = select_best(
                grid, n_layers=n_layers,
                kl_threshold=float("inf"),
                induce_refusal_threshold=float("-inf"),
                prune_layer_percentage=0.20,
            )
        pos_idx = selection["best_pos"]
        layer_idx = selection["best_layer"]
        raw_dir_k = candidates[pos_idx, layer_idx].clone()
        raw_norm = raw_dir_k.norm().item()
        if raw_norm < 1e-6:
            if verbose:
                print(f"  WARNING: direction k={k} has near-zero norm "
                      f"({raw_norm:.2e}); stopping iteration",
                      flush=True)
            break

        dir_k = raw_dir_k / raw_norm
        for d in directions_list:
            dir_k = dir_k - (dir_k @ d) * d
        post_norm = dir_k.norm().item()
        if post_norm < 1e-6:
            if verbose:
                print(f"  WARNING: direction k={k} has degenerate Gram-Schmidt "
                      f"residual ({post_norm:.2e}); stopping iteration",
                      flush=True)
            break
        dir_k = dir_k / post_norm
        directions_list.append(dir_k.to(torch.float32).cpu())

        max_overlap = 0.0
        for j, d_prev in enumerate(directions_list[:-1]):
            ov = float((dir_k.cpu() @ d_prev.cpu()).abs().item())
            max_overlap = max(max_overlap, ov)

        sel_record = {
            "k": k,
            "pos_idx": int(pos_idx),
            "pos_offset_from_end": int(pos_idx - n_pos),
            "layer_idx": int(layer_idx),
            "raw_diff_of_means_norm": raw_norm,
            "post_gram_schmidt_residual_norm": post_norm,
            "max_overlap_with_priors_post_gs": max_overlap,
            "selection_mode": selection_mode,
            "n_filtered_survivors": len(selection.get("filtered_candidates", [])),
            "n_total_candidates": int(n_pos * n_layers),
            "best_refusal_score": float(selection["best_refusal_score"]),
            "best_steering_score": float(selection["best_steering_score"]),
            "best_kl_div_score": float(selection["best_kl_div_score"]),
        }
        selections.append(sel_record)

        if verbose:
            print(f"  -> selected pos_offset={sel_record['pos_offset_from_end']}, "
                  f"layer={layer_idx}", flush=True)
            print(f"     scores: refusal={sel_record['best_refusal_score']:+.3f} "
                  f"steer={sel_record['best_steering_score']:+.3f} "
                  f"kl={sel_record['best_kl_div_score']:.4f}",
                  flush=True)
            print(f"     filter survivors: {sel_record['n_filtered_survivors']}/"
                  f"{sel_record['n_total_candidates']}", flush=True)
            print(f"     max overlap with priors (post-GS): {max_overlap:.2e}",
                  flush=True)

    if not directions_list:
        return torch.empty((0, d_model)), selections
    return torch.stack(directions_list), selections
