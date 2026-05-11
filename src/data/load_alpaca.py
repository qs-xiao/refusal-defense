"""Load and length-match the Alpaca harmless-prompt subset.

This module is a stub. The canonical implementation is gated on .

Expected interface:

 >>> dataset = load_alpaca(split="train", n=500, length_match_to=advbench_set, seed=42)
 >>> # length-matched against the harmful set per token count of the prompt
"""

from __future__ import annotations


def load_alpaca(
    *,
    split: str,
    n: int | None = None,
    length_match_to: list[dict] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Load and length-match an Alpaca harmless-prompt subset.

 Args:
 split: One of "train", "held_out", or "full".
 n: Optional cap; if length-matching, n is matched against the reference set.
 length_match_to: Optional reference prompt set to length-match against.
 seed: Seed for the shuffled selection.

 Returns:
 A list of {"prompt_id", "prompt", "source", "hash"} dicts.

 Raises:
 NotImplementedError: until is accepted and this stub is replaced.
 """
    raise NotImplementedError(
        "load_alpaca is a stub. Implement after (prompt-set + split) is accepted."
    )
