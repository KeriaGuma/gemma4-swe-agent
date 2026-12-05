"""Student-aligned teacher rollout budgets and monotonic deadline enforcement."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

AGENT_SECONDS = 480
OUTER_SECONDS = 510
COUNTED_TOOLS = 28
MAX_TURNS = 80
COMMAND_TIMEOUT_SECONDS = 240
EXEMPT_TOOLS = frozenset({"get_status", "submit_patch"})


@dataclass(frozen=True)
class BudgetProfile:
    agent_seconds: int = AGENT_SECONDS
    outer_seconds: int = OUTER_SECONDS
    counted_tools: int = COUNTED_TOOLS
    max_turns: int = MAX_TURNS
    command_timeout_seconds: int = COMMAND_TIMEOUT_SECONDS

    def assert_matches_runtime(self, effective_budget: dict[str, Any]) -> None:
        expected = {
            "max_time_minutes": self.agent_seconds / 60,
            "max_tool_calls": self.counted_tools,
            "max_turns": self.max_turns,
            "timeout_seconds": self.command_timeout_seconds,
        }
        if effective_budget != expected:
            raise ValueError(f"teacher_student_budget_drift: {effective_budget} != {expected}")


def build_budget_annotation(
    *,
    agent_remaining_seconds: float,
    tool_calls_used: int,
    llm_calls_used: int,
    started_monotonic: float,
    strategy: str,
    profile: BudgetProfile = BudgetProfile(),
    now: float | None = None,
) -> dict[str, Any]:
    """Compute a unified absolute deadline aligned across queueing, retries, and provider wait."""
    current = time.monotonic() if now is None else now
    wall_left = max(0.0, profile.outer_seconds - (current - started_monotonic))
    agent_left = max(0.0, float(agent_remaining_seconds))
    return {
        "strategy": strategy,
        "teacher_agent_seconds": profile.agent_seconds,
        "teacher_outer_seconds": profile.outer_seconds,
        "teacher_wall_seconds_remaining": wall_left,
        "teacher_agent_seconds_remaining": agent_left,
        "request_deadline_monotonic": current + min(agent_left, wall_left),
        "max_tool_calls": profile.counted_tools,
        "counted_tool_calls_remaining": max(0, profile.counted_tools - tool_calls_used),
        "max_turns": profile.max_turns,
        "turns_remaining": max(0, profile.max_turns - llm_calls_used),
        "provider_wait_counts_towards_budget": True,
    }


def resolve_request_deadline(
    annotation: dict[str, Any],
    *,
    profile: BudgetProfile = BudgetProfile(),
    now: float | None = None,
) -> float:
    """Validate and clamp a request deadline to the current monotonic clock."""
    current = time.monotonic() if now is None else now
    if annotation["teacher_agent_seconds"] != profile.agent_seconds:
        raise ValueError("agent_budget_limit_mismatch")
    if annotation["teacher_outer_seconds"] != profile.outer_seconds:
        raise ValueError("outer_budget_limit_mismatch")
    deadline = float(annotation["request_deadline_monotonic"])
    if not math.isfinite(deadline) or deadline <= current:
        raise TimeoutError("teacher_budget_exhausted")
    return min(deadline, current + profile.agent_seconds)


def provider_timeout_seconds(
    deadline_monotonic: float,
    *,
    per_call_cap: float = 75.0,
    now: float | None = None,
) -> float:
    """Compute the HTTP timeout for a single provider call without exceeding the shared deadline."""
    current = time.monotonic() if now is None else now
    remaining = deadline_monotonic - current
    if remaining <= 0:
        raise TimeoutError("teacher_budget_exhausted")
    return min(per_call_cap, remaining)


def evaluate_budget_outcome(
    *,
    agent_elapsed_seconds: float,
    outer_elapsed_seconds: float,
    tool_calls_used: int,
    llm_calls_used: int,
    profile: BudgetProfile = BudgetProfile(),
) -> dict[str, Any]:
    """Summarize budget compliance for a completed rollout episode."""
    passed = (
        agent_elapsed_seconds <= profile.agent_seconds
        and outer_elapsed_seconds <= profile.outer_seconds
        and tool_calls_used <= profile.counted_tools
        and llm_calls_used <= profile.max_turns
    )
    return {
        "passed": passed,
        "agent_seconds": agent_elapsed_seconds,
        "collection_outer_seconds": outer_elapsed_seconds,
        "counted_tool_calls": tool_calls_used,
        "llm_calls": llm_calls_used,
        "limits": {
            "agent_seconds": profile.agent_seconds,
            "outer_seconds": profile.outer_seconds,
            "counted_tools": profile.counted_tools,
            "turns": profile.max_turns,
        },
    }
