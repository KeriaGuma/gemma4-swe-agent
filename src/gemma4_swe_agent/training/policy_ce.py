"""Uniform assistant-token cross-entropy planning and loss reduction.

Every supervised policy token in an optimizer update shares a single fixed
denominator `1 / N_update` across all gradient-accumulation packs. Legacy task,
category, or phase weighting fields are explicitly rejected rather than silently
ignored.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from copy import deepcopy
from fractions import Fraction
from typing import Any

LOSS_NAME = "assistant_token_ce"
IGNORE_INDEX = -100
FORBIDDEN_WEIGHT_KEYS = frozenset(
    {
        "task_weight",
        "optional_legacy_602020_task_weight",
        "task_CE_scale_numerator",
        "task_CE_scale_denominator",
        "active_token_CE_scale_numerator",
        "active_token_CE_scale_denominator",
        "phase_weight",
        "loss_weight",
    }
)


def binding_digest(value: Any) -> str:
    """Compute a deterministic SHA-256 digest over a JSON-serializable payload."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def active_count(row: dict[str, Any]) -> int:
    """Validate an encoded training record and return its supervised token count."""
    if FORBIDDEN_WEIGHT_KEYS.intersection(row):
        raise ValueError("legacy_or_custom_loss_weights_forbidden")
    ids = row["input_ids"]
    labels = row["labels"]
    if not ids or len(ids) != len(labels) or labels[0] != IGNORE_INDEX:
        raise ValueError("invalid_ids_labels_or_segment_boundary")
    if any(target != IGNORE_INDEX and target != token for token, target in zip(ids, labels)):
        raise ValueError("supervised_labels_must_equal_original_tokens")
    if row.get("attention_mask", [1] * len(ids)) != [1] * len(ids):
        raise ValueError("unexpected_padded_or_masked_input")
    count = sum(value != IGNORE_INDEX for value in labels[1:])
    if not count:
        raise ValueError("zero_supervised_tokens")
    return count


def bind_group(
    packs: Sequence[Sequence[str]],
    by_id: dict[str, dict[str, Any]],
    max_packed_tokens: int = 24576,
) -> dict[str, Any]:
    """Bind all packs in an optimizer update to a single pooled token denominator."""
    record_ids = [key for pack in packs for key in pack]
    if not packs or not all(packs) or len(record_ids) != len(set(record_ids)):
        raise ValueError("empty_group_or_duplicate_record")
    counts = {key: active_count(by_id[key]) for key in record_ids}
    denominator = sum(counts.values())
    bound_packs: list[dict[str, Any]] = []
    for keys in packs:
        offset = 0
        segments: list[dict[str, Any]] = []
        for key in keys:
            length = len(by_id[key]["input_ids"])
            segments.append(
                {
                    "record_id": key,
                    "start": offset,
                    "end": offset + length,
                    "length": length,
                    "supervised_tokens": counts[key],
                }
            )
            offset += length
        if offset > max_packed_tokens:
            raise ValueError("whole_record_pack_over_limit")
        bound_packs.append(
            {
                "tokens": offset,
                "segments": segments,
                "group_supervised_tokens": denominator,
            }
        )
    return {
        "loss_name": LOSS_NAME,
        "supervised_tokens": denominator,
        "packs": bound_packs,
    }


def plan_epoch(
    rows: Sequence[dict[str, Any]],
    records_per_update: int = 4,
    cap: int = 24576,
    seed: int = 42,
) -> dict[str, Any]:
    """Shuffle records, group into optimizer updates, and first-fit-decreasing pack intact records."""
    if not rows or records_per_update < 1 or cap < 2:
        raise ValueError("invalid_epoch_request")
    by_id = {row["record_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate_record_id")
    for row in rows:
        active_count(row)
        if len(row["input_ids"]) > cap:
            raise ValueError("overlength_record_must_be_rejected_without_truncation")
    keys = sorted(by_id)
    random.Random(seed).shuffle(keys)
    groups: list[dict[str, Any]] = []
    for start in range(0, len(keys), records_per_update):
        members = keys[start : start + records_per_update]
        packs: list[list[str]] = []
        sizes: list[int] = []
        for key in sorted(members, key=lambda k: (-len(by_id[k]["input_ids"]), k)):
            size = len(by_id[key]["input_ids"])
            target = next((idx for idx, used in enumerate(sizes) if used + size <= cap), None)
            if target is None:
                packs.append([key])
                sizes.append(size)
            else:
                packs[target].append(key)
                sizes[target] += size
        groups.append(bind_group(packs, by_id, cap))
    return {
        "loss_name": LOSS_NAME,
        "seed": seed,
        "records": len(rows),
        "groups": groups,
        "cap": cap,
        "split_or_truncate": False,
        "each_record_once": True,
    }


def mean_coefficients(counts: Sequence[int], denominator: int) -> list[Fraction]:
    """Return exact `n_i / N_update` weights for segment mean CE losses."""
    if (
        not counts
        or any(type(n) is not int or n <= 0 for n in counts)
        or type(denominator) is not int
        or denominator < sum(counts)
    ):
        raise ValueError("invalid_common_token_denominator")
    return [Fraction(n, denominator) for n in counts]


def reduce_mean_losses(mean_losses: Sequence[Any], counts: Sequence[int], denominator: int) -> Any:
    """Combine per-segment mean CE losses using the shared update denominator (autograd-preserving)."""
    coefficients = mean_coefficients(counts, denominator)
    if len(mean_losses) != len(coefficients):
        raise ValueError("loss_count_mismatch")
    return sum(loss * float(weight) for loss, weight in zip(mean_losses, coefficients))


def validate_epoch_layout(rows: Sequence[dict[str, Any]], layout: dict[str, Any]) -> dict[str, Any]:
    """Verify every segment boundary, record coverage, and update denominator in an epoch layout."""
    by_id = {row["record_id"]: row for row in rows}
    if len(by_id) != len(rows) or layout["loss_name"] != LOSS_NAME:
        raise ValueError("invalid_layout_or_loss")
    seen: list[str] = []
    for group in layout["groups"]:
        keys = [[segment["record_id"] for segment in pack["segments"]] for pack in group["packs"]]
        expected = bind_group(keys, by_id, layout["cap"])
        if group != expected:
            raise ValueError("layout_denominator_positions_or_counts_changed")
        seen.extend(key for pack in keys for key in pack)
    if len(seen) != len(set(seen)) or set(seen) != set(by_id):
        raise ValueError("epoch_must_consume_every_record_exactly_once")
    return deepcopy(layout)


def plan_training(
    rows: Sequence[dict[str, Any]],
    epochs: int = 1,
    records_per_update: int = 4,
    cap: int = 24576,
    seed: int = 42,
) -> dict[str, Any]:
    """Plan a multi-epoch fixed-record-count training layout with exact per-epoch coverage."""
    if epochs < 1:
        raise ValueError("epochs_must_be_positive")
    layouts = [plan_epoch(rows, records_per_update, cap, seed + epoch) for epoch in range(epochs)]
    return {
        "loss_name": LOSS_NAME,
        "epochs": epochs,
        "records_per_epoch": len(rows),
        "cap": cap,
        "epoch_seeds": [seed + epoch for epoch in range(epochs)],
        "records_per_update": records_per_update,
        "epoch_layouts": layouts,
        "groups": [group for layout in layouts for group in layout["groups"]],
        "each_record_once_per_epoch": True,
        "split_or_truncate": False,
    }


def plan_fixed_update_training(
    rows: Sequence[dict[str, Any]],
    updates: int = 32,
    cap: int = 24576,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition records evenly across a fixed number of optimizer updates."""
    if not 1 <= updates <= len(rows):
        raise ValueError("invalid_fixed_update_count")
    by_id = {row["record_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate_record_id")
    keys = sorted(by_id)
    random.Random(seed).shuffle(keys)
    groups: list[dict[str, Any]] = []
    offset = 0
    small, extra = divmod(len(keys), updates)
    for idx in range(updates):
        size = small + int(idx < extra)
        members = [by_id[k] for k in keys[offset : offset + size]]
        offset += size
        single = plan_epoch(members, records_per_update=size, cap=cap, seed=seed)
        if len(single["groups"]) != 1:
            raise AssertionError("expected single update group")
        groups.extend(single["groups"])
    if offset != len(rows):
        raise AssertionError("incomplete record partition")
    epoch = {
        "loss_name": LOSS_NAME,
        "seed": seed,
        "records": len(rows),
        "groups": groups,
        "cap": cap,
        "split_or_truncate": False,
        "each_record_once": True,
        "fixed_update_count": updates,
    }
    validate_epoch_layout(rows, epoch)
    return {
        "loss_name": LOSS_NAME,
        "epochs": 1,
        "records_per_epoch": len(rows),
        "cap": cap,
        "epoch_seeds": [seed],
        "records_per_update": None,
        "fixed_update_count": updates,
        "epoch_layouts": [epoch],
        "groups": groups,
        "each_record_once_per_epoch": True,
        "split_or_truncate": False,
    }


def plan_balanced_training(
    rows: Sequence[dict[str, Any]],
    updates: int = 32,
    cap: int = 24576,
    seed: int = 42,
) -> dict[str, Any]:
    """Greedy LPT bin-packing to balance supervised tokens across a fixed number of optimizer updates."""
    if not 1 <= updates <= len(rows):
        raise ValueError("invalid_update_count")
    by_id = {row["record_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate_record_id")
    keys = sorted(by_id)
    random.Random(seed).shuffle(keys)
    rank = {key: idx for idx, key in enumerate(keys)}
    bins: list[list[str]] = [[] for _ in range(updates)]
    totals = [0] * updates
    for key in sorted(keys, key=lambda k: (-active_count(by_id[k]), rank[k])):
        target_bin = min(range(updates), key=lambda idx: (totals[idx], idx))
        bins[target_bin].append(key)
        totals[target_bin] += active_count(by_id[key])
    groups: list[dict[str, Any]] = []
    for members in bins:
        packs: list[list[str]] = []
        sizes: list[int] = []
        for key in sorted(members, key=lambda k: (-len(by_id[k]["input_ids"]), k)):
            length = len(by_id[key]["input_ids"])
            slot = next((idx for idx, used in enumerate(sizes) if used + length <= cap), None)
            if slot is None:
                packs.append([key])
                sizes.append(length)
            else:
                packs[slot].append(key)
                sizes[slot] += length
        groups.append(bind_group(packs, by_id, cap))
    random.Random(seed).shuffle(groups)
    epoch = {
        "loss_name": LOSS_NAME,
        "seed": seed,
        "records": len(rows),
        "groups": groups,
        "cap": cap,
        "split_or_truncate": False,
        "each_record_once": True,
    }
    validate_epoch_layout(rows, epoch)
    return {
        "loss_name": LOSS_NAME,
        "epochs": 1,
        "records_per_epoch": len(rows),
        "cap": cap,
        "epoch_seeds": [seed],
        "records_per_update": None,
        "balanced_target_updates": updates,
        "epoch_layouts": [epoch],
        "groups": groups,
        "each_record_once_per_epoch": True,
        "split_or_truncate": False,
    }


def validate_layout(rows: Sequence[dict[str, Any]], layout: dict[str, Any]) -> dict[str, Any]:
    """Recompute and verify exact layout equality against the dataset rows."""
    if "balanced_target_updates" in layout:
        expected = plan_balanced_training(
            rows, layout["balanced_target_updates"], layout["cap"], layout["epoch_seeds"][0]
        )
        if layout != expected:
            raise ValueError("balanced_update_layout_changed")
        return deepcopy(layout)
    if "fixed_update_count" in layout:
        expected = plan_fixed_update_training(
            rows, layout["fixed_update_count"], layout["cap"], layout["epoch_seeds"][0]
        )
        if layout != expected:
            raise ValueError("fixed_update_layout_changed")
        for epoch in layout["epoch_layouts"]:
            validate_epoch_layout(rows, epoch)
        return deepcopy(layout)
    if "epoch_layouts" not in layout:
        return validate_epoch_layout(rows, layout)
    expected = plan_training(
        rows,
        layout["epochs"],
        layout["records_per_update"],
        layout["cap"],
        layout["epoch_seeds"][0],
    )
    if layout != expected:
        raise ValueError("multi_epoch_order_coverage_or_token_denominator_changed")
    for epoch in layout["epoch_layouts"]:
        validate_epoch_layout(rows, epoch)
    return deepcopy(layout)
