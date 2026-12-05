"""Explicit optimizer-update learning rate schedule decoupled from packing and accumulation."""

from __future__ import annotations

import math
from typing import Any


def learning_rate(
    update: int,
    *,
    total_updates: int = 32,
    warmup_updates: int = 3,
    peak_lr: float = 3e-6,
) -> float:
    """Compute linear-warmup + cosine-decay LR for a 1-based optimizer update step."""
    if not 1 <= update <= total_updates or not 0 < warmup_updates < total_updates:
        raise ValueError("Invalid one-based optimizer update or warmup window")
    if update <= warmup_updates:
        return peak_lr * update / warmup_updates
    progress = (update - warmup_updates) / (total_updates - warmup_updates)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def apply_learning_rate(optimizer: Any, update: int, **kwargs: Any) -> float:
    """Apply `learning_rate(update, **kwargs)` to every parameter group on an optimizer."""
    value = learning_rate(update, **kwargs)
    for group in optimizer.param_groups:
        group["lr"] = value
    return value
