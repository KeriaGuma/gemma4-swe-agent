"""Tests for pooled token-CE batch planning, prefix coalescing, and optimizer LR scheduling."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_swe_agent.training.lr_schedule import apply_learning_rate, learning_rate
from gemma4_swe_agent.training.policy_ce import (
    IGNORE_INDEX,
    active_count,
    binding_digest,
    mean_coefficients,
    plan_balanced_training,
    plan_epoch,
    plan_fixed_update_training,
    plan_training,
    reduce_mean_losses,
    validate_layout,
)
from gemma4_swe_agent.training.prefix_coalesce import coalesce_exact_prefixes


def _make_record(record_id: str, episode_id: str, request_index: int, ids: list[int], sup_start: int) -> dict:
    labels = [IGNORE_INDEX] * sup_start + ids[sup_start:]
    return {
        "record_id": record_id,
        "episode_id": episode_id,
        "request_index": request_index,
        "input_ids": ids,
        "labels": labels,
        "supervised_spans": [{"start": sup_start, "end": len(ids)}],
        "provenance": {"source": record_id},
    }


class TestPolicyCEAndCoalesce(unittest.TestCase):
    def test_exact_prefix_coalescing_fuses_and_splits_on_compaction(self) -> None:
        r1 = _make_record("ep1:req1", "ep1", 1, [10, 11, 12, 13], sup_start=2)
        r2 = _make_record("ep1:req2", "ep1", 2, [10, 11, 12, 13, 14, 15, 16], sup_start=5)
        # Simulated compaction changes prefix -> must emit a separate chain
        r3 = _make_record("ep1:req3", "ep1", 3, [99, 14, 15, 16, 17, 18], sup_start=4)

        chains = coalesce_exact_prefixes([r1, r2, r3])
        self.assertEqual(len(chains), 2)
        self.assertEqual(chains[0]["source_view_ids"], ["ep1:req1", "ep1:req2"])
        self.assertEqual(chains[0]["labels"], [IGNORE_INDEX, IGNORE_INDEX, 12, 13, IGNORE_INDEX, 15, 16])
        self.assertEqual(chains[1]["source_view_ids"], ["ep1:req3"])
        self.assertEqual(active_count(chains[0]) + active_count(chains[1]), 6)

    def test_coalescing_rejects_double_supervision(self) -> None:
        r1 = _make_record("ep1:req1", "ep1", 1, [10, 11, 12, 13], sup_start=2)
        r2 = _make_record("ep1:req2", "ep1", 2, [10, 11, 12, 13, 14], sup_start=3)
        with self.assertRaisesRegex(ValueError, "policy_output_would_be_supervised_twice"):
            coalesce_exact_prefixes([r1, r2])

    def test_active_count_rejects_forbidden_legacy_weights(self) -> None:
        row = _make_record("r1", "ep1", 1, [1, 2, 3, 4], sup_start=2)
        row["task_weight"] = 0.5
        with self.assertRaisesRegex(ValueError, "legacy_or_custom_loss_weights_forbidden"):
            active_count(row)

    def test_pooled_denominator_reduction_and_balanced_planning(self) -> None:
        rows = [
            _make_record(f"r{i}", f"ep{i}", 1, list(range(1, 20 + i * 3)), sup_start=5)
            for i in range(6)
        ]
        layout = plan_balanced_training(rows, updates=3, cap=64, seed=42)
        validated = validate_layout(rows, layout)
        self.assertEqual(validated, layout)
        self.assertEqual(len(layout["groups"]), 3)
        self.assertEqual(
            sum(g["supervised_tokens"] for g in layout["groups"]),
            sum(active_count(r) for r in rows),
        )

        # Also check fixed-update and epoch planners
        fixed = plan_fixed_update_training(rows, updates=2, cap=128, seed=7)
        self.assertEqual(validate_layout(rows, fixed), fixed)
        epoch_plan = plan_training(rows, epochs=1, records_per_update=2, cap=128, seed=7)
        self.assertEqual(validate_layout(rows, epoch_plan), epoch_plan)

        # Verify exact token-pooled mean reduction matches direct token mean
        coeffs = mean_coefficients([3, 7], 10)
        self.assertEqual(coeffs, [Fraction(3, 10), Fraction(7, 10)])
        reduced = reduce_mean_losses([2.0, 4.0], [3, 7], 10)
        self.assertAlmostEqual(reduced, (2.0 * 3 + 4.0 * 7) / 10, places=9)

        # Digest determinism
        self.assertEqual(binding_digest(layout), binding_digest(validated))

    def test_overlength_record_is_rejected_without_truncation(self) -> None:
        row = _make_record("long", "ep", 1, list(range(50)), sup_start=10)
        with self.assertRaisesRegex(ValueError, "overlength_record_must_be_rejected_without_truncation"):
            plan_epoch([row], records_per_update=1, cap=32, seed=1)

    def test_lr_schedule_warmup_and_cosine_decay(self) -> None:
        self.assertAlmostEqual(learning_rate(1, total_updates=10, warmup_updates=2, peak_lr=1e-5), 5e-6)
        self.assertAlmostEqual(learning_rate(2, total_updates=10, warmup_updates=2, peak_lr=1e-5), 1e-5)
        self.assertAlmostEqual(learning_rate(10, total_updates=10, warmup_updates=2, peak_lr=1e-5), 0.0)
        mid = learning_rate(6, total_updates=10, warmup_updates=2, peak_lr=1e-5)
        self.assertAlmostEqual(mid, 5e-6, places=12)

        class DummyOpt:
            def __init__(self) -> None:
                self.param_groups = [{"lr": 0.0}, {"lr": 0.0}]

        opt = DummyOpt()
        applied = apply_learning_rate(opt, 2, total_updates=10, warmup_updates=2, peak_lr=3e-6)
        self.assertTrue(math.isclose(applied, 3e-6))
        self.assertEqual([g["lr"] for g in opt.param_groups], [applied, applied])


if __name__ == "__main__":
    unittest.main()
