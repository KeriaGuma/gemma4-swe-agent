"""Online Error-Correction (OEC) data flywheel: diagnostics, takeover routing, and budget alignment."""

from gemma4_swe_agent.oec.budget import (
    AGENT_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    COUNTED_TOOLS,
    EXEMPT_TOOLS,
    MAX_TURNS,
    OUTER_SECONDS,
    BudgetProfile,
    build_budget_annotation,
    evaluate_budget_outcome,
    provider_timeout_seconds,
    resolve_request_deadline,
)
from gemma4_swe_agent.oec.diagnostics import detect_repetition, reference_nll, replay_messages
from gemma4_swe_agent.oec.policy import (
    benign_search_command,
    extract_tool_calls,
    feedback_evidence,
    repetition_gate,
    supervision_candidate,
    switch_decision,
)

__all__ = [
    "AGENT_SECONDS",
    "COMMAND_TIMEOUT_SECONDS",
    "COUNTED_TOOLS",
    "EXEMPT_TOOLS",
    "MAX_TURNS",
    "OUTER_SECONDS",
    "BudgetProfile",
    "benign_search_command",
    "build_budget_annotation",
    "detect_repetition",
    "evaluate_budget_outcome",
    "extract_tool_calls",
    "feedback_evidence",
    "provider_timeout_seconds",
    "reference_nll",
    "repetition_gate",
    "replay_messages",
    "resolve_request_deadline",
    "supervision_candidate",
    "switch_decision",
]
