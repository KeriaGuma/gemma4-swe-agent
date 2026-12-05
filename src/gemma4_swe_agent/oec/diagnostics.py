"""Pure diagnostic reductions for agent traces: replay reconstruction, repetition detection, and NLL."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any


def replay_messages(trace: dict[str, Any], before_step: int) -> list[dict[str, Any]]:
    """Reconstruct chat messages from an agent trace strictly prior to `before_step`."""
    messages: list[dict[str, Any]] = []
    found = False
    for step in trace["steps"]:
        if step["step_id"] == before_step:
            found = True
            break
        source = step["source"]
        if source in ("system", "user"):
            messages.append({"role": source, "content": step["message"]})
            continue
        if source != "agent":
            raise ValueError(f"Unsupported trace event source: {source!r}")
        tool_calls = step.get("tool_calls") or []
        if len(tool_calls) != 1:
            raise ValueError("Expected exactly one retained tool call per historical step")
        call = tool_calls[0]
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        text = step.get("message") or ""
        if step.get("extra", {}).get("event_type") == "thinking":
            message["reasoning"] = text
        else:
            message["content"] = text
        arguments = call["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        message["tool_calls"] = [
            {
                "id": call["tool_call_id"],
                "type": "function",
                "function": {"name": call["function_name"], "arguments": arguments},
            }
        ]
        observation = step.get("observation") or {}
        if "content" not in observation:
            raise ValueError("Missing actual tool observation in trace step")
        obs_tool = observation.get("extra", {}).get("tool_name")
        if obs_tool is not None and obs_tool != call["function_name"]:
            raise ValueError(f"Observation tool mismatch: {obs_tool} != {call['function_name']}")
        messages.extend(
            [
                message,
                {"role": "tool", "tool_call_id": call["tool_call_id"], "content": observation["content"]},
            ]
        )
    if not found or not messages or messages[-1]["role"] not in ("tool", "user"):
        raise ValueError("Replay prefix did not terminate cleanly at a tool or user boundary")
    return messages


def detect_repetition(text: str) -> dict[str, Any]:
    """Detect degenerate line-level or 12-gram text repetition while ignoring short structural lines."""
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 20]
    counts = Counter(lines)
    max_line_repeat = max(counts.values(), default=0)
    repeated_line_share = sum(n for n in counts.values() if n >= 4) / max(1, len(lines))

    words = re.findall(r"[\w']+", text)
    grams = Counter(tuple(words[i : i + 12]) for i in range(max(0, len(words) - 11)))
    max_word12_repeat = max(grams.values(), default=0)
    duplicate_word12_ratio = sum(n - 1 for n in grams.values()) / max(1, sum(grams.values()))

    repetitive = (
        len(text) >= 300 and max_line_repeat >= 4 and repeated_line_share >= 0.5
    ) or (
        len(words) >= 80 and max_word12_repeat >= 5 and duplicate_word12_ratio >= 0.5
    )
    raw_tool_names = re.findall(r"<\|tool_call>call:(\w+)\{", text)
    return {
        "repetitive": repetitive,
        "substantive_lines": len(lines),
        "unique_substantive_lines": len(counts),
        "max_line_repeat": max_line_repeat,
        "repeated_line_share": repeated_line_share,
        "max_word12_repeat": max_word12_repeat,
        "duplicate_word12_ratio": duplicate_word12_ratio,
        "raw_tool_names": raw_tool_names,
        "complete_tool_delimiters": text.count("<tool_call|>"),
        "turn_end_present": "<turn|>" in text,
        "characters": len(text),
    }


def reference_nll(logprobs: Sequence[float | None], start: int, end: int) -> dict[str, float | int]:
    """Compute token count, sum NLL, and mean NLL over a verified span of reference log-probabilities."""
    values = logprobs[start:end]
    if len(values) != end - start or not values or any(v is None or not math.isfinite(v) for v in values):
        raise ValueError("reference_logprobs_not_covered")
    clean = [float(v) for v in values]  # type: ignore[arg-type]
    total_nll = -sum(clean)
    return {"tokens": len(clean), "sum_nll": total_nll, "mean_nll": total_nll / len(clean)}
