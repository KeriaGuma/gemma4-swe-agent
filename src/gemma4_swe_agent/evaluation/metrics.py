"""Dual-metric (strict vs. functional) paired reduction and trace usage verification."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def is_strict_success(
    item: dict[str, Any],
    max_agent_seconds: float = 480.0,
    max_outer_seconds: float = 510.0,
) -> bool:
    """Strict success requires functional resolution, explicit submission, zero errors, and budget compliance."""
    loop = item.get("agent_loop_seconds")
    return bool(
        item.get("resolved") is True
        and item.get("patch_submitted")
        and not item.get("agent_error")
        and loop is not None
        and loop <= max_agent_seconds
        and item["student_elapsed_seconds"] <= max_outer_seconds
    )


def reduce_results(
    results: Sequence[dict[str, Any]],
    instance_ids: Sequence[str],
    *,
    max_agent_seconds: float = 480.0,
) -> dict[str, Any]:
    """Compute per-arm summary counts and task-level paired comparisons."""
    arms_summary: dict[str, Any] = {}
    for arm in ("real", "base"):
        rows = [r for r in results if r["arm"] == arm]
        arms_summary[arm] = {
            "completed": len(rows),
            "strict_success": sum(bool(r["primary_success"]) for r in rows),
            "functional_success": sum(r.get("resolved") is True for r in rows),
            "unknown": sum(r.get("resolved") is None for r in rows),
            "explicit_submissions": sum(bool(r.get("patch_submitted")) for r in rows),
            "timeouts": sum("timeout" in (r.get("agent_error") or "").lower() for r in rows),
            "mean_student_seconds": statistics.mean(r["student_elapsed_seconds"] for r in rows) if rows else None,
            "mean_failure_penalized_agent_seconds": (
                statistics.mean(
                    min(r.get("agent_loop_seconds") or max_agent_seconds, max_agent_seconds)
                    if r["primary_success"]
                    else max_agent_seconds
                    for r in rows
                )
                if rows
                else None
            ),
            "prompt_tokens": sum(r.get("usage", {}).get("prompt_tokens", 0) for r in rows),
            "completion_tokens": sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows),
            "cached_tokens": sum(r.get("usage", {}).get("cached_tokens", 0) for r in rows),
            "llm_calls": sum(r.get("llm_calls", 0) for r in rows),
            "budget_tool_calls": sum(r.get("tool_calls", 0) for r in rows),
            "trace_tool_attempts": sum(r.get("behavior", {}).get("tool_attempts", 0) for r in rows),
        }

    pairs: list[dict[str, Any]] = []
    for key in instance_ids:
        arm_map = {r["arm"]: r for r in results if r["instance_id"] == key}
        if set(arm_map) != {"real", "base"}:
            continue
        real_row, base_row = arm_map["real"], arm_map["base"]
        pairs.append(
            {
                "instance_id": key,
                "real_strict": real_row["primary_success"],
                "base_strict": base_row["primary_success"],
                "strict_delta": int(real_row["primary_success"]) - int(base_row["primary_success"]),
                "both_functional_known": (
                    real_row.get("resolved") is not None and base_row.get("resolved") is not None
                ),
                "real_minus_base_student_seconds": (
                    real_row["student_elapsed_seconds"] - base_row["student_elapsed_seconds"]
                ),
                "real_minus_base_output_tokens": (
                    real_row.get("usage", {}).get("completion_tokens", 0)
                    - base_row.get("usage", {}).get("completion_tokens", 0)
                ),
                "common_strict_success": bool(real_row["primary_success"] and base_row["primary_success"]),
            }
        )

    common_latency_deltas = [p["real_minus_base_student_seconds"] for p in pairs if p["common_strict_success"]]
    return {
        "arms": arms_summary,
        "paired_count": len(pairs),
        "pairs": pairs,
        "real_only_strict": sum(p["strict_delta"] == 1 for p in pairs),
        "base_only_strict": sum(p["strict_delta"] == -1 for p in pairs),
        "common_success_latency_delta_mean": (
            statistics.mean(common_latency_deltas) if common_latency_deltas else None
        ),
        "limitation": (
            "Single stochastic rollout per arm/task; combine with repeated runs "
            "and matched-prefix probes for variance control."
        ),
    }


def behavior_and_usage(folder: Path, item: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify token usage across trace logs and extract tool-timing diagnostics."""
    folder = Path(folder)
    audit_doc = json.loads((folder / "tool-audit.json").read_text(encoding="utf-8"))
    native_trace = json.loads((folder / "agent-trace.json").read_text(encoding="utf-8"))

    fields = ("prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens")
    sums: Counter[str] = Counter()
    entries: Counter[str] = Counter()

    for step in native_trace["steps"]:
        for key, value in (step.get("metrics") or {}).items():
            if key in fields and isinstance(value, (int, float)):
                sums[key] += value
                entries[key] += 1

    mapping = {
        "prompt_tokens": "total_prompt_tokens",
        "completion_tokens": "total_completion_tokens",
        "cached_tokens": "total_cached_tokens",
        "total_tokens": "total_tokens",
    }
    for key, metric_name in mapping.items():
        if entries[key] != item["llm_calls"]:
            raise AssertionError(f"Usage entry count mismatch for {key}: {entries[key]} != {item['llm_calls']}")
        if sums[key] != native_trace["final_metrics"][metric_name]:
            raise AssertionError(f"Final metric mismatch for {key}: {sums[key]} != {native_trace['final_metrics'][metric_name]}")

    if sums["total_tokens"] != sums["prompt_tokens"] + sums["completion_tokens"]:
        raise AssertionError("total_tokens != prompt_tokens + completion_tokens")
    if sums["prompt_tokens"] != audit_doc["trace_summary"]["total_prompt_tokens"]:
        raise AssertionError("Prompt token count differs between native trace and tool audit")
    if sums["completion_tokens"] != audit_doc["trace_summary"]["total_completion_tokens"]:
        raise AssertionError("Completion token count differs between native trace and tool audit")

    calls = [e for e in audit_doc["tool_entries"] if e["type"] == "tool_call"]
    edits = [e for e in calls if e["tool"] in {"edit_file", "write_file"}]
    reads = [
        e
        for e in calls
        if e["tool"] in {"read_file", "get_code_neighbors", "search_similar_code", "get_code_subgraph"}
    ]
    submits = [e for e in calls if e["tool"] == "submit_patch"]
    commands = [str(e.get("args", {}).get("command", "")) for e in calls if e["tool"] == "run_command"]

    behavior = {
        "tool_attempts": len(calls),
        "tool_breakdown": dict(Counter(e["tool"] for e in calls)),
        "first_read_tool_seconds": reads[0]["elapsed_s"] if reads else None,
        "first_edit_tool_seconds": edits[0]["elapsed_s"] if edits else None,
        "submit_seconds": submits[-1]["elapsed_s"] if submits else None,
        "repeated_command_candidates": {cmd: cnt for cmd, cnt in Counter(commands).items() if cnt > 1},
    }
    return {
        "usage": dict(sums),
        "usage_entry_counts": dict(entries),
        "native_final_metrics": native_trace["final_metrics"],
        "usage_verified": True,
        "behavior": behavior,
    }
