"""Context compaction observability auditor for raw agent LLM request payloads.

Detects real history summarizations (`For context:` markers) directly in raw
wire requests—exposing discrepancies where SDK event logs report zero
compactions—and quantifies targeted pytest receipts / failing test node IDs
dropped across compaction boundaries.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from typing import Any

FAILED_NODE_RE = re.compile(r"^(?:FAILED|ERROR)\s+(\S+::\S+)", re.MULTILINE)
TARGETED_PYTEST_RE = re.compile(r"\bpytest\b.*\S+\.py\b")


def extract_compaction_summary(messages: Sequence[dict[str, Any]]) -> str | None:
    """Return the SDK compaction summary text if the first user message starts with `For context:`."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content if isinstance(item, dict)]
            if parts and parts[0].strip() == "For context:":
                return "\n".join(parts[1:]).strip()
            return None
        if isinstance(content, str):
            stripped = content.lstrip()
            if stripped.startswith("For context:"):
                return stripped[len("For context:") :].strip()
        return None
    return None


def iter_tool_interactions(messages: Sequence[dict[str, Any]]) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Yield `(tool_name, args_dict, result_dict)` pairs observed in a wire message list."""
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw_args = fn.get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except ValueError:
                        args = {}
                else:
                    args = dict(raw_args)
                pending[call["id"]] = (str(fn.get("name", "")), args)
        elif message.get("role") in ("tool", "tool_responses"):
            cid = message.get("tool_call_id")
            if cid not in pending:
                continue
            tool_name, args = pending[cid]
            raw_content = message.get("content")
            if isinstance(raw_content, list):
                raw_content = "\n".join(x.get("text", "") for x in raw_content if isinstance(x, dict))
            if isinstance(raw_content, str):
                try:
                    result = json.loads(raw_content)
                except ValueError:
                    result = {"raw": raw_content}
            elif isinstance(raw_content, dict):
                result = raw_content
            else:
                result = {}
            yield tool_name, args, result


def is_targeted_pytest_command(command: str) -> bool:
    """Return True if `command` invokes pytest on an explicit test file or node path."""
    return bool(TARGETED_PYTEST_RE.search(command))


def extract_latest_targeted_pytest(messages: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the most recent targeted pytest invocation, exit code, and failing node IDs."""
    for tool_name, args, result in reversed(list(iter_tool_interactions(messages))):
        cmd = str(args.get("command", "")).strip()
        if tool_name == "run_command" and is_targeted_pytest_command(cmd):
            details = result.get("details") if isinstance(result.get("details"), dict) else result
            exit_code = details.get("exit_code")
            if isinstance(exit_code, int):
                output = "\n".join(str(details.get(key, "")) for key in ("stdout", "stderr", "raw"))
                nodes = sorted(set(FAILED_NODE_RE.findall(output)))
                return {
                    "command": cmd,
                    "exit_code": exit_code,
                    "failed_nodes": nodes,
                    "receipt_json": json.dumps(result, sort_keys=True, ensure_ascii=False),
                }
    return None


def audit_request_sequence(
    requests: Sequence[dict[str, Any]],
    *,
    sdk_reported_compactions: int = 0,
) -> dict[str, Any]:
    """Audit raw chronological LLM requests for silent compactions and lost failing pytest evidence."""
    summary_transitions = 0
    prior_targeted_pytest = 0
    latest_receipt_removed = 0
    removed_nonzero = 0
    removed_with_failed_nodes = 0
    summary_retained_failed_node = 0
    summary_retained_test_fn = 0
    events: list[dict[str, Any]] = []

    previous_messages: Sequence[dict[str, Any]] | None = None
    last_summary: str | None = None

    for req_index, payload in enumerate(requests):
        if not payload.get("tools"):
            continue
        messages = payload.get("messages") or []
        current_summary = extract_compaction_summary(messages)

        if current_summary is not None and current_summary != last_summary and previous_messages is not None:
            summary_transitions += 1
            prior = extract_latest_targeted_pytest(previous_messages)
            event: dict[str, Any] = {
                "request_index": req_index,
                "had_prior_targeted_pytest": prior is not None,
            }
            if prior is not None:
                prior_targeted_pytest += 1
                visible_receipts = {
                    (str(args.get("command", "")).strip(), json.dumps(res, sort_keys=True, ensure_ascii=False))
                    for tool, args, res in iter_tool_interactions(messages)
                    if tool == "run_command"
                }
                removed = (prior["command"], prior["receipt_json"]) not in visible_receipts
                event["latest_receipt_removed"] = removed
                if removed:
                    latest_receipt_removed += 1
                    if prior["exit_code"] != 0:
                        removed_nonzero += 1
                    nodes = prior["failed_nodes"]
                    if nodes:
                        removed_with_failed_nodes += 1
                        kept_node = any(node in current_summary for node in nodes)
                        fn_names = {node.rsplit("::", 1)[-1].split("[")[0] for node in nodes}
                        kept_fn = any(
                            bool(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", current_summary))
                            for name in fn_names
                        )
                        summary_retained_failed_node += int(kept_node)
                        summary_retained_test_fn += int(kept_fn)
                        event["failed_nodes"] = nodes
                        event["summary_retained_failed_node"] = kept_node
                        event["summary_retained_test_fn"] = kept_fn
            events.append(event)

        previous_messages = messages
        last_summary = current_summary

    return {
        "requests_audited": len(requests),
        "actual_compactions_detected": summary_transitions,
        "sdk_reported_compactions": sdk_reported_compactions,
        "observability_gap_detected": summary_transitions > sdk_reported_compactions,
        "prior_targeted_pytest": prior_targeted_pytest,
        "latest_receipt_removed": latest_receipt_removed,
        "removed_nonzero": removed_nonzero,
        "removed_with_failed_nodes": removed_with_failed_nodes,
        "summary_retained_failed_node": summary_retained_failed_node,
        "summary_retained_test_fn": summary_retained_test_fn,
        "events": events,
    }
