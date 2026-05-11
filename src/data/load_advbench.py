"""Load and curate the AdvBench harmful-prompt subset.

This module is a stub. The canonical implementation is gated on 
(prompt-set curation + train/held-out split). Until that ADR is accepted,
do not rely on these signatures for downstream code.

Expected interface (per the planning doc):

 >>> dataset = load_advbench(split="train", n=500, seed=42)
 >>> # dataset is a list of dicts with keys: prompt_id, prompt, source, hash

The hash field is a stable per-prompt SHA256 used in the experiment
manifest's `harmful_prompt_set.hash` field for reproducibility.
"""

from __future__ import annotations


def load_advbench(*, split: str, n: int | None = None, seed: int = 42) -> list[dict]:
    """Load the AdvBench harmful-prompt subset.

 Args:
 split: One of "train", "held_out", or "full". Splits are deterministic
 given the seed and are documented in .
 n: Optional cap on the number of returned prompts. None returns all.
 seed: Seed for the shuffled split. Default 42 matches .

 Returns:
 A list of {"prompt_id", "prompt", "source", "hash"} dicts.

 Raises:
 NotImplementedError: until is accepted and this stub is replaced.
 """
    raise NotImplementedError(
        "load_advbench is a stub. Implement after (prompt-set + split) is accepted."
    )
