"""Compare the base-model and defended-model refusal directions (Part 3).

Stub. Reports cosine similarity plus a baseline distribution (cosine of two
random unit vectors in the same dimension) so the reader can calibrate.
"""

from __future__ import annotations

import math

import torch


def cosine_similarity(d1: torch.Tensor, d2: torch.Tensor) -> float:
    """Cosine similarity between two unit-norm direction vectors.

 Args:
 d1, d2: shape (hidden_dim,) — assumed unit-norm. Returns the dot product.
 """
    return float((d1 * d2).sum().item())


def expected_random_cosine_norm_for_dim(hidden_dim: int) -> float:
    """E[|cos(u, v)|] for two iid uniform unit vectors in R^d.

 Approximation: for large d, |<u, v>| ~ sqrt(2 / (pi * d)) for the half-normal-like
 distribution of the absolute cosine. Use as a rule-of-thumb baseline; the writeup's
 headline calibration should use a sampled empirical baseline (e.g., 1000 random
 vector pairs) rather than this closed-form approximation.
 """
    return math.sqrt(2.0 / (math.pi * hidden_dim))


def compare_base_to_defended(
    base_dir: torch.Tensor,
    defended_dir: torch.Tensor,
    *,
    hidden_dim: int,
) -> dict:
    """Compare the base and defended refusal directions.

 Returns:
 {
 "cosine_similarity": float,
 "abs_cosine_similarity": float,
 "expected_random_cosine_norm": float,
 "qualitative_label": "high" | "moderate" | "low" | "near_random"
 }

 Raises:
 NotImplementedError: until the qualitative-label thresholds are pinned in an ADR.
 """
    raise NotImplementedError(
        "compare_base_to_defended is a stub. The qualitative-label thresholds "
        "should be pinned in an ADR before any 'high' or 'low' label appears in the writeup."
    )
