"""Exact native prefix chain coalescing across multi-turn agent requests.

When sequential agent turns share an exact token-identical prefix, their
supervised label spans are fused into a single training chain without
double-supervising any policy output. Whenever context compaction or thought
serialization alters the prefix, a separate real-context chain is preserved
rather than fabricating a stitched history.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from gemma4_swe_agent.training.policy_ce import IGNORE_INDEX


def coalesce_exact_prefixes(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fuse token-identical native prefixes while supervising each policy output exactly once."""
    chains: list[dict[str, Any]] = []
    before_tokens = sum(sum(x != IGNORE_INDEX for x in row["labels"][1:]) for row in records)
    all_sources: list[str] = []

    for source in records:
        row = deepcopy(source)
        row["source_view_ids"] = [source["record_id"]]
        row["request_indices"] = [source["request_index"]]
        row["kind"] = "native_complete_policy_chain"
        all_sources.append(source["record_id"])
        previous = chains[-1] if chains else None

        if (
            previous is not None
            and previous["episode_id"] == row["episode_id"]
            and row["request_index"] > previous["request_indices"][-1]
            and row["input_ids"][: len(previous["input_ids"])] == previous["input_ids"]
        ):
            for idx, label in enumerate(previous["labels"]):
                if label != IGNORE_INDEX:
                    if row["labels"][idx] != IGNORE_INDEX:
                        raise ValueError("policy_output_would_be_supervised_twice")
                    row["labels"][idx] = label
            row["supervised_spans"] = previous.get("supervised_spans", []) + row.get("supervised_spans", [])
            row["source_view_ids"] = previous["source_view_ids"] + row["source_view_ids"]
            row["request_indices"] = previous["request_indices"] + row["request_indices"]
            row["source_native_provenance"] = previous["source_native_provenance"] + [
                deepcopy(source.get("provenance", {}))
            ]
            chains.pop()
        else:
            row["source_native_provenance"] = [deepcopy(source.get("provenance", {}))]

        row["record_id"] = f"{row['episode_id']}:chain{row['request_indices'][0]}-{row['request_indices'][-1]}"
        row["provenance"] = {
            "native_exact_prefix_chain": True,
            "policy_outputs_supervised_once": len(row["source_view_ids"]),
            "source_view_ids": row["source_view_ids"],
        }
        chains.append(row)

    after_tokens = sum(sum(x != IGNORE_INDEX for x in row["labels"][1:]) for row in chains)
    emitted = [key for row in chains for key in row["source_view_ids"]]
    if before_tokens != after_tokens or emitted != all_sources or len(all_sources) != len(set(all_sources)):
        raise ValueError("policy_target_coverage_changed_during_prefix_fusion")
    return chains
