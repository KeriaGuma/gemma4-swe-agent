"""Backwards-compatible re-export of dual-metric paired evaluation helpers."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma4_swe_agent.evaluation.metrics import (  # noqa: E402
    behavior_and_usage,
    is_strict_success,
    reduce_results,
)

__all__ = ["behavior_and_usage", "is_strict_success", "reduce_results"]
