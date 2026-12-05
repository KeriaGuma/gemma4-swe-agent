"""Token-level loss-mask sanitization for multi-turn agent SFT trajectories.

Addresses two empirically validated failure modes:
1. Empty-thought control boundary mis-supervision: masking artificially inserted
   `<|channel>thought\\n<channel|>` token sequences prevents early entry-action
   collapse without modifying context tokens.
2. Noisy/ungrounded assistant turn cleaning: zeroes labels (`-100`) on audited
   noisy assistant spans while preserving full multi-turn `input_ids` context
   for downstream recovery turns.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from gemma4_swe_agent.training.policy_ce import IGNORE_INDEX


def find_subsequence_spans(tokens: Sequence[int], pattern: Sequence[int]) -> list[tuple[int, int]]:
    """Return all non-overlapping `[start, end)` spans where `tokens` matches `pattern`."""
    pat_len = len(pattern)
    if pat_len == 0 or pat_len > len(tokens):
        return []
    spans: list[tuple[int, int]] = []
    idx = 0
    limit = len(tokens) - pat_len
    while idx <= limit:
        if list(tokens[idx : idx + pat_len]) == list(pattern):
            spans.append((idx, idx + pat_len))
            idx += pat_len
        else:
            idx += 1
    return spans


def mask_empty_thought_boundaries(
    rows: Sequence[dict[str, Any]],
    empty_thought_token_ids: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mask supervised labels matching an empty-thought control sequence across encoded rows."""
    if not empty_thought_token_ids:
        raise ValueError("empty_thought_token_ids must be non-empty")

    cleaned: list[dict[str, Any]] = []
    before_supervised = 0
    masked_tokens = 0
    affected_records = 0
    masked_occurrences = 0

    for source in rows:
        row = deepcopy(source)
        ids = row["input_ids"]
        labels = row["labels"]
        if len(ids) != len(labels):
            raise ValueError(f"input_ids/labels length mismatch in {row.get('record_id')}")
        before_supervised += sum(val != IGNORE_INDEX for val in labels[1:])

        row_masked = 0
        for start, end in find_subsequence_spans(ids, empty_thought_token_ids):
            span_had_supervision = False
            for pos in range(start, end):
                if labels[pos] != IGNORE_INDEX:
                    labels[pos] = IGNORE_INDEX
                    row_masked += 1
                    span_had_supervision = True
            if span_had_supervision:
                masked_occurrences += 1

        if row_masked > 0:
            affected_records += 1
            masked_tokens += row_masked
        cleaned.append(row)

    after_supervised = before_supervised - masked_tokens
    report = {
        "records_total": len(rows),
        "records_affected": affected_records,
        "masked_occurrences": masked_occurrences,
        "before_supervised_tokens": before_supervised,
        "masked_tokens": masked_tokens,
        "after_supervised_tokens": after_supervised,
        "masked_fraction": (masked_tokens / before_supervised) if before_supervised else 0.0,
    }
    return cleaned, report


def mask_noisy_spans(
    row: dict[str, Any],
    spans_to_mask: Sequence[tuple[int, int]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Zero out supervision on specified `[start, end)` spans while keeping `input_ids` untouched."""
    cleaned = deepcopy(row)
    ids = cleaned["input_ids"]
    labels = cleaned["labels"]
    if len(ids) != len(labels):
        raise ValueError("input_ids/labels length mismatch")

    before = sum(val != IGNORE_INDEX for val in labels[1:])
    masked = 0
    for start, end in spans_to_mask:
        if not (0 <= start <= end <= len(labels)):
            raise ValueError(f"Span out of bounds: {(start, end)} for length {len(labels)}")
        for pos in range(start, end):
            if labels[pos] != IGNORE_INDEX:
                labels[pos] = IGNORE_INDEX
                masked += 1

    after = sum(val != IGNORE_INDEX for val in labels[1:])
    receipt = {
        "record_id": cleaned.get("record_id"),
        "before_supervised_tokens": before,
        "masked_tokens": masked,
        "after_supervised_tokens": after,
        "context_only_after_mask": after == 0,
        "input_ids_unchanged": True,
    }
    return cleaned, receipt


def audit_supervision_boundaries(
    rows: Sequence[dict[str, Any]],
    *,
    forbidden_supervised_patterns: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    """Audit encoded SFT rows for boundary integrity and leaked forbidden control token supervision."""
    violations: list[dict[str, Any]] = []
    total_supervised = 0

    for row in rows:
        rid = row.get("record_id")
        ids = row["input_ids"]
        labels = row["labels"]
        if not ids or len(ids) != len(labels):
            violations.append({"record_id": rid, "reason": "length_mismatch_or_empty"})
            continue
        if labels[0] != IGNORE_INDEX:
            violations.append({"record_id": rid, "reason": "position_zero_supervised"})
        for pos, (tok, lab) in enumerate(zip(ids, labels)):
            if lab != IGNORE_INDEX and lab != tok:
                violations.append({"record_id": rid, "reason": "label_token_mismatch", "position": pos})
                break
        total_supervised += sum(val != IGNORE_INDEX for val in labels[1:])
        for pat in forbidden_supervised_patterns:
            for start, end in find_subsequence_spans(ids, pat):
                if any(labels[pos] != IGNORE_INDEX for pos in range(start, end)):
                    violations.append(
                        {
                            "record_id": rid,
                            "reason": "forbidden_control_pattern_supervised",
                            "span": [start, end],
                        }
                    )

    return {
        "passed": not violations,
        "records_checked": len(rows),
        "total_supervised_tokens": total_supervised,
        "violation_count": len(violations),
        "violations": violations,
    }
