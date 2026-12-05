"""Tests for OEC takeover routing, benign search filtering, repetition gates, and budget deadlines."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_swe_agent.oec.budget import (
    BudgetProfile,
    build_budget_annotation,
    evaluate_budget_outcome,
    provider_timeout_seconds,
    resolve_request_deadline,
)
from gemma4_swe_agent.oec.diagnostics import detect_repetition, reference_nll
from gemma4_swe_agent.oec.policy import (
    benign_search_command,
    feedback_evidence,
    repetition_gate,
    supervision_candidate,
    switch_decision,
)


class TestOECFlywheel(unittest.TestCase):
    def test_benign_search_classifier_allows_readonly_grep_and_rejects_shell_chains(self) -> None:
        self.assertTrue(benign_search_command("git grep -n 'foo|bar'"))
        self.assertTrue(benign_search_command("timeout 10 rg -n pattern src/ | grep -v test"))
        self.assertFalse(benign_search_command("grep foo bar; rm -rf /tmp/x"))
        self.assertFalse(benign_search_command("pytest tests/test_a.py"))
        self.assertFalse(benign_search_command("grep $(whoami) file.py"))

    def test_feedback_evidence_distinguishes_benign_no_match_from_test_failure(self) -> None:
        rows = [
            {
                "actor": "student",
                "request_kind": "step",
                "request_index": 1,
                "response_message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "run_command", "arguments": '{"command": "git grep missing"}'},
                        },
                        {
                            "id": "call_2",
                            "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_x.py"}'},
                        },
                    ]
                },
            }
        ]
        messages = [
            {"role": "tool", "tool_call_id": "call_1", "content": '{"exit_code": 1, "stderr": ""}'},
            {"role": "tool", "tool_call_id": "call_2", "content": '{"exit_code": 1, "stderr": "AssertionError"}'},
        ]
        ev = feedback_evidence(rows, messages)
        self.assertEqual([e["category"] for e in ev], ["search_no_match", "test_command_failure"])
        self.assertEqual([e["trigger"] for e in ev], [False, True])

        policy = {
            "early_switch_on_actual_error": True,
            "maximum_student_counted_tools": 10,
            "maximum_student_elapsed_seconds": 200,
            "policy_requests_before_switch": 8,
        }
        decision = switch_decision(rows, elapsed_seconds=30.0, policy=policy, messages=messages, counted_tools=2)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision["reason"], "observed_student_tool_or_test_error")

    def test_repetition_gate_masks_student_loops_but_rejects_expert_loops(self) -> None:
        loop_text = ("I will inspect the same broken function carefully again.\n") * 10
        self.assertTrue(detect_repetition(loop_text)["repetitive"])

        student_loop_rows = [
            {"actor": "student", "request_kind": "step", "request_index": 1, "response_message": {"content": loop_text}},
            {"actor": "expert", "request_kind": "step", "request_index": 2, "response_message": {"content": "Fixed cleanly."}},
        ]
        gate_ok = repetition_gate(student_loop_rows)
        self.assertTrue(gate_ok["passed"])
        self.assertEqual(len(gate_ok["masked_student_text_loops"]), 1)
        self.assertFalse(supervision_candidate(student_loop_rows[0]))
        self.assertTrue(supervision_candidate(student_loop_rows[1]))

        expert_loop_rows = [
            {"actor": "expert", "request_kind": "step", "request_index": 1, "response_message": {"content": loop_text}},
        ]
        gate_fail = repetition_gate(expert_loop_rows)
        self.assertFalse(gate_fail["passed"])

    def test_budget_deadline_and_reference_nll(self) -> None:
        profile = BudgetProfile()
        ann = build_budget_annotation(
            agent_remaining_seconds=120.0,
            tool_calls_used=5,
            llm_calls_used=8,
            started_monotonic=1000.0,
            strategy="oec_takeover",
            profile=profile,
            now=1100.0,
        )
        deadline = resolve_request_deadline(ann, profile=profile, now=1100.0)
        self.assertAlmostEqual(deadline, 1220.0)
        self.assertAlmostEqual(provider_timeout_seconds(deadline, per_call_cap=75.0, now=1100.0), 75.0)
        self.assertAlmostEqual(provider_timeout_seconds(deadline, per_call_cap=75.0, now=1200.0), 20.0)

        out = evaluate_budget_outcome(
            agent_elapsed_seconds=310.0, outer_elapsed_seconds=325.0, tool_calls_used=12, llm_calls_used=18
        )
        self.assertTrue(out["passed"])

        nll = reference_nll([-0.5, -1.0, -1.5, -2.0], 1, 3)
        self.assertEqual(nll["tokens"], 2)
        self.assertAlmostEqual(nll["mean_nll"], 1.25)


if __name__ == "__main__":
    unittest.main()
