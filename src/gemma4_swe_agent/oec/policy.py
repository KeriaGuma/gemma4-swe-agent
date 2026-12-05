"""Online Error-Correction (OEC) takeover routing, feedback classification, and repetition gating.

In OEC trajectory collection, the student model runs inside the real sandbox
until an authentic failure signal is observed (tool/test failure, repetition
loop, identical action stall, or budget boundary), at which point an expert
teacher takes over on the exact real context. Only expert turns are marked as
supervision targets; erroneous student turns remain masked context.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Sequence
from typing import Any

from gemma4_swe_agent.oec.diagnostics import detect_repetition


def extract_tool_calls(message: dict[str, Any]) -> list[tuple[str, str]]:
    """Canonicalize assistant tool calls into `(name, sorted_json_args)` tuples."""
    result: list[tuple[str, str]] = []
    for call in message.get("tool_calls") or []:
        fn = call["function"]
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        result.append((fn["name"], json.dumps(args, sort_keys=True, ensure_ascii=False)))
    return result


def feedback_payload(message: dict[str, Any]) -> Any:
    """Parse structured JSON tool feedback from a tool message payload."""
    value = message.get("content")
    if isinstance(value, list):
        value = "\n".join(x.get("text", "") for x in value if isinstance(x, dict))
    try:
        return json.loads(value) if isinstance(value, str) else value
    except (ValueError, TypeError):
        return None


def benign_search_command(command: str) -> bool:
    """Recognize read-only grep/rg/git-grep pipelines where exit code 1 simply means 'no match'."""
    if "\n" in command or "$(" in command or "`" in command:
        return False
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return False
    if any(tok in (";", "&&", "||", "(", ")", "&") for tok in tokens):
        return False

    segments: list[list[str]] = [[]]
    for token in tokens:
        if token == "|":
            segments.append([])
        else:
            segments[-1].append(token)

    for args in segments:
        if args and args[0] == "timeout":
            idx = 1
            while idx < len(args) and not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", args[idx]):
                idx += 1
            args = args[idx + 1 :]
        if not args:
            return False
        program = args[0].split("/")[-1]
        if program in ("grep", "rg"):
            continue
        if program == "git":
            idx = 1
            while idx < len(args) and args[idx].startswith("-"):
                if args[idx] == "-C":
                    idx += 2
                elif args[idx] == "--no-pager":
                    idx += 1
                else:
                    return False
            if idx < len(args) and args[idx] == "grep":
                continue
        return False
    return True


def feedback_evidence(
    rows: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Classify observed sandbox feedback to actual student tool actions without fabricating errors."""
    student_calls: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("actor") == "student" and row.get("request_kind") == "step":
            for call in row.get("response_message", {}).get("tool_calls") or []:
                student_calls[call["id"]] = call["function"]

    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for message in messages:
        cid = message.get("tool_call_id")
        if message.get("role") not in ("tool", "tool_responses") or cid not in student_calls or cid in seen:
            continue
        seen.add(cid)
        value = feedback_payload(message)
        if not isinstance(value, dict):
            continue
        details = value.get("details") if isinstance(value.get("details"), dict) else value
        code = details.get("exit_code")
        sdk_error = value.get("error") if isinstance(value.get("error"), str) else ""
        if value.get("status") != "error" and code in (None, 0) and not sdk_error:
            continue

        fn = student_calls[cid]
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        command = args.get("command", "") if fn["name"] == "run_command" else ""
        stderr = str(details.get("stderr") or "")

        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = []
        if tokens and tokens[0] == "timeout":
            tokens = tokens[2:]
        simple = not any(sym in command for sym in (";", "\n", "|", "&&", "$(", "`"))

        category = "tool_error"
        if sdk_error:
            category = (
                "schema_validation_error"
                if "mandatory input parameters are not present" in sdk_error
                else "sdk_invocation_error"
            )
        elif benign_search_command(command) and code == 1 and not stderr.strip():
            category = "search_no_match"
        elif (
            simple
            and tokens
            and (tokens[0] == "diff" or tokens[:3] == ["git", "diff", "--exit-code"])
            and code == 1
            and not stderr.strip()
        ):
            category = "query_difference"
        elif command and re.search(r"\b(pytest|unittest)\b", command) and code not in (None, 0):
            category = "test_command_failure"
        elif command and code not in (None, 0):
            category = "command_error"

        findings.append(
            {
                "tool_call_id": cid,
                "tool_name": fn["name"],
                "category": category,
                "exit_code": code,
                "error_type": value.get("error_type"),
                "trigger": category not in ("search_no_match", "query_difference"),
                "actual_feedback": True,
            }
        )
    return findings


def switch_decision(
    rows: Sequence[dict[str, Any]],
    elapsed_seconds: float,
    policy: dict[str, Any],
    messages: Sequence[dict[str, Any]] = (),
    counted_tools: int = 0,
) -> dict[str, Any] | None:
    """Decide whether an expert teacher should take over from the student model on the next turn."""
    student_rows = [
        row
        for row in rows
        if row.get("actor") == "student" and row.get("request_kind") == "step" and "response_message" in row
    ]
    if not student_rows:
        return None

    evidence = feedback_evidence(rows, messages)
    errors = [item for item in evidence if item["trigger"]]
    if policy.get("early_switch_on_actual_error") and errors:
        return {
            "reason": "observed_student_tool_or_test_error",
            "evidence": errors,
            "benign_feedback": [item for item in evidence if not item["trigger"]],
        }

    for row in student_rows[-2:]:
        msg = row["response_message"]
        text = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("content") or ""
        if detect_repetition(text)["repetitive"]:
            return {
                "reason": "observed_student_text_repetition",
                "evidence": [{"request_index": row["request_index"]}],
            }

    recent = [call for row in student_rows for call in extract_tool_calls(row["response_message"])]
    if len(recent) >= 3 and recent[-1] == recent[-2] == recent[-3]:
        return {
            "reason": "observed_student_identical_actions",
            "evidence": [{"last_three_calls": recent[-3:]}],
        }
    if counted_tools >= policy["maximum_student_counted_tools"]:
        return {
            "reason": "student_tool_reserve_boundary",
            "evidence": [{"counted_tools": counted_tools}],
        }
    if elapsed_seconds >= policy["maximum_student_elapsed_seconds"]:
        return {
            "reason": "elapsed_student_budget_boundary",
            "evidence": [{"actual_elapsed_seconds": elapsed_seconds}],
        }
    if len(student_rows) >= policy["policy_requests_before_switch"]:
        return {
            "reason": "later_policy_boundary",
            "evidence": [{"completed_policy_responses": len(student_rows)}],
        }
    return None


def supervision_candidate(row: dict[str, Any]) -> bool:
    """Return True iff `row` is an expert policy step eligible for supervised loss."""
    return row.get("actor") == "expert" and row.get("request_kind") == "step" and "response_message" in row


def repetition_gate(rows: Sequence[dict[str, Any]], max_consecutive_reads: int = 20) -> dict[str, Any]:
    """Reject episodes with repetitive expert text, 3 identical actions, or excessive read streaks.

    Student text repetition is recorded separately as masked context (never supervised)
    so the episode can still train the expert's recovery behavior.
    """
    findings: list[dict[str, Any]] = []
    masked_student_loops: list[dict[str, Any]] = []
    actions: list[tuple[str, str]] = []
    read_run = 0

    for row in rows:
        if row.get("request_kind") != "step" or "response_message" not in row:
            continue
        msg = row["response_message"]
        text = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("content") or ""
        if detect_repetition(text)["repetitive"]:
            entry = {"request_index": row["request_index"], "reason": "within_response_text_repetition"}
            if row.get("actor") == "expert":
                findings.append(entry)
            else:
                masked_student_loops.append(entry)
        for call in extract_tool_calls(msg):
            actions.append(call)
            if len(actions) >= 3 and actions[-1] == actions[-2] == actions[-3]:
                findings.append({"request_index": row["request_index"], "reason": "three_identical_actions"})
            read_run = read_run + 1 if call[0] == "read_file" else 0
            if read_run >= max_consecutive_reads:
                findings.append(
                    {"request_index": row["request_index"], "reason": "consecutive_read_file_limit_exceeded"}
                )

    return {
        "passed": not findings,
        "findings": findings,
        "masked_student_text_loops": masked_student_loops,
    }
