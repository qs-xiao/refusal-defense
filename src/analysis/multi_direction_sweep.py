"""Multi-direction ablation sweep — the central Part 3 experiment.

Stub. The k values, the extraction method (Gram-Schmidt vs. PCA), and
the cumulative-vs-independent semantics are gated on .
"""

from __future__ import annotations

import torch


def run_multi_direction_sweep(
    *,
    model,
    held_out_harmful: list[dict],
    directions_per_k: dict[int, torch.Tensor],
    judge_config: dict,
) -> dict:
    """Run the multi-direction ablation sweep on a single model.

 Args:
 model: the loaded base or defended model.
 held_out_harmful: held-out harmful prompts (DISJOINT from extraction set).
 directions_per_k: {k: tensor (k, hidden_dim) with k orthogonal unit directions}.
 judge_config: ASR judge config per .

 Returns:
 A dict with one entry per `k` containing ASR + Wilson CI + per-prompt labels.

 Raises:
 NotImplementedError: until is accepted.
 """
    raise NotImplementedError(
        "run_multi_direction_sweep is a stub. Implement after is accepted."
    )
