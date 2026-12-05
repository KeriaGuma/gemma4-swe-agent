"""Offline tree-structured GRPO math: group advantage normalization, thinking-budget masking, and clipped surrogate weights."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from gemma4_swe_agent.rl.token_tree import count_flat_input_tokens, make_trees


def compute_group_advantages(
    rewards: Sequence[int | float],
    *,
    std_epsilon: float = 1e-4,
    require_mixed_binary: bool = True,
) -> list[float]:
    """Compute zero-mean group-normalized GRPO advantages `(r - mean) / (std + eps)`."""
    if not rewards:
        raise ValueError("Group rewards must be non-empty")
    vals = [float(r) for r in rewards]
    if require_mixed_binary and set(vals) != {0.0, 1.0}:
        raise ValueError(f"Expected mixed binary group rewards {{0, 1}}, got {set(vals)}")
    mean = sum(vals) / len(vals)
    variance = sum((r - mean) ** 2 for r in vals) / len(vals)
    std = math.sqrt(variance)
    return [(r - mean) / (std + std_epsilon) for r in vals]


def forced_thinking_stop_mask(
    prompt_tokens: Sequence[int],
    action_tokens: Sequence[int],
    *,
    opening_token: int,
    closing_token: int,
    thinking_budget: int = 4096,
) -> list[bool]:
    """Mark deterministic budget-forced `</thought>` stop tokens so they are excluded from policy-gradient loss."""
    suffix = prompt_tokens[-16:]
    last_open = max((idx for idx, tok in enumerate(suffix) if tok == opening_token), default=-1)
    last_close = max((idx for idx, tok in enumerate(suffix) if tok == closing_token), default=-1)
    thinking = last_open > last_close
    spent = 0
    forced = [False] * len(action_tokens)
    for idx, tok in enumerate(action_tokens):
        if tok == opening_token:
            thinking = True
            spent = 0
        elif tok == closing_token:
            forced[idx] = thinking and spent >= thinking_budget - 1
            thinking = False
        elif thinking:
            spent += 1
    return forced


def grpo_clipped_surrogate_weights(
    current_logprobs: Sequence[float],
    behavior_logprobs: Sequence[float],
    valid_mask: Sequence[bool],
    *,
    advantage: float,
    denominator: float,
    ratio_clip: float = 0.2,
    log_ratio_clamp: float = 20.0,
) -> dict[str, Any]:
    """Compute PPO/GRPO clipped surrogate objective and per-token gradient coefficients (pure Python reference)."""
    if not (len(current_logprobs) == len(behavior_logprobs) == len(valid_mask)) or not current_logprobs:
        raise ValueError("Logprob and mask lengths must match and be non-empty")
    if denominator <= 0:
        raise ValueError("Denominator must be positive")

    coeffs: list[float] = []
    objective = 0.0
    clipped_tokens = 0

    for cur, old, is_valid in zip(current_logprobs, behavior_logprobs, valid_mask, strict=True):
        diff = float(cur) - float(old)
        if not math.isfinite(diff):
            raise ValueError("Non-finite log-probability difference")
        clamped = max(-log_ratio_clamp, min(log_ratio_clamp, diff))
        ratio = math.exp(clamped)
        clipped = max(1.0 - ratio_clip, min(1.0 + ratio_clip, ratio))
        unclipped_obj = ratio * advantage
        clipped_obj = clipped * advantage
        active = unclipped_obj <= clipped_obj
        weight = (1.0 / denominator) if is_valid else 0.0
        objective -= min(unclipped_obj, clipped_obj) * weight
        if not active and is_valid:
            clipped_tokens += 1
        coeff = (ratio * advantage * weight) if (active and abs(diff) < log_ratio_clamp) else 0.0
        coeffs.append(coeff)

    return {
        "objective": objective,
        "coefficients": coeffs,
        "clipped_tokens": clipped_tokens,
        "valid_tokens": sum(bool(v) for v in valid_mask),
    }


def audit_tree_replay_savings(
    trajectories: Sequence[dict[str, Any]],
    *,
    tree_capacity: int = 32768,
    block_size: int = 128,
) -> dict[str, Any]:
    """Measure flat-vs-tree token positions and pack counts across a batch of multi-turn trajectories."""
    flat_positions = 0
    tree_positions = 0
    padded_positions = 0
    packs = 0
    largest_pack = 0

    for row in trajectories:
        turns = row["turns"]
        if not turns:
            continue
        longest_turn = max(len(t["prompt"]) + len(t["action"]) - 1 for t in turns)
        cap = max(tree_capacity, longest_turn)
        flat_positions += count_flat_input_tokens(turns)
        for tree in make_trees(turns, cap):
            length = len(tree.tokens)
            padded = ((length + block_size - 1) // block_size) * block_size
            tree_positions += length
            padded_positions += padded
            packs += 1
            largest_pack = max(largest_pack, length)

    compression_ratio = (flat_positions / tree_positions) if tree_positions else 1.0
    return {
        "trajectories": len(trajectories),
        "flat_positions": flat_positions,
        "tree_positions": tree_positions,
        "padded_model_positions": padded_positions,
        "packs": packs,
        "largest_pack": largest_pack,
        "compression_ratio": compression_ratio,
    }
