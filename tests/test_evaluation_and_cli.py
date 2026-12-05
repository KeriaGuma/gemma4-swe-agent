"""Tests for repository isolation gate, dual-metric paired reduction, and unified CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_swe_agent.cli import main as cli_main
from gemma4_swe_agent.evaluation.isolation import assert_manifest_isolation
from gemma4_swe_agent.evaluation.metrics import behavior_and_usage, is_strict_success, reduce_results


class TestEvaluationAndCLI(unittest.TestCase):
    def test_isolation_gate_passes_clean_manifest_and_blocks_holdout_repo_and_slug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.jsonl"
            clean.write_text(
                json.dumps({"instance_id": "acme__totally-new-pkg-42", "repo": "acme/totally-new-pkg"}) + "\n",
                encoding="utf-8",
            )
            res = assert_manifest_isolation(clean)
            self.assertTrue(res["passed"])
            self.assertEqual(res["task_metadata_count"], 1)

            # Leak via repository name from Lite50 v2 holdout
            leaked = Path(tmp) / "leaked.json"
            leaked.write_text(json.dumps([{"repo": "sympy/sympy", "instance_id": "sympy__sympy-99999"}]), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "EVALUATION_DATA_OVERLAP"):
                assert_manifest_isolation(leaked)

            # CLI wrapper works standalone without editable install
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "eval/assert_eval_isolation.py"), str(clean)],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["passed"])

    def test_strict_success_and_paired_reduction(self) -> None:
        ok = {
            "instance_id": "org__repo-1",
            "arm": "real",
            "resolved": True,
            "patch_submitted": True,
            "agent_error": None,
            "agent_loop_seconds": 200.0,
            "student_elapsed_seconds": 210.0,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 400},
            "llm_calls": 4,
            "tool_calls": 3,
        }
        ok["primary_success"] = is_strict_success(ok)
        self.assertTrue(ok["primary_success"])

        timed_out_functional = {
            "instance_id": "org__repo-1",
            "arm": "base",
            "resolved": True,
            "patch_submitted": False,
            "agent_error": "Agent timeout after 480s",
            "agent_loop_seconds": 481.0,
            "student_elapsed_seconds": 490.0,
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "cached_tokens": 300},
            "llm_calls": 6,
            "tool_calls": 5,
        }
        timed_out_functional["primary_success"] = is_strict_success(timed_out_functional)
        self.assertFalse(timed_out_functional["primary_success"])

        summary = reduce_results([ok, timed_out_functional], ["org__repo-1"])
        self.assertEqual(summary["paired_count"], 1)
        self.assertEqual(summary["real_only_strict"], 1)
        self.assertEqual(summary["base_only_strict"], 0)
        self.assertEqual(summary["arms"]["base"]["functional_success"], 1)
        self.assertEqual(summary["arms"]["base"]["strict_success"], 0)
        self.assertEqual(summary["arms"]["base"]["timeouts"], 1)

    def test_behavior_and_usage_cross_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "agent-trace.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {"metrics": {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 50, "total_tokens": 120}},
                            {"metrics": {"prompt_tokens": 150, "completion_tokens": 30, "cached_tokens": 100, "total_tokens": 180}},
                        ],
                        "final_metrics": {
                            "total_prompt_tokens": 250,
                            "total_completion_tokens": 50,
                            "total_cached_tokens": 150,
                            "total_tokens": 300,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (folder / "tool-audit.json").write_text(
                json.dumps(
                    {
                        "trace_summary": {"total_prompt_tokens": 250, "total_completion_tokens": 50},
                        "tool_entries": [
                            {"type": "tool_call", "tool": "read_file", "elapsed_s": 5.0, "args": {}},
                            {"type": "tool_call", "tool": "edit_file", "elapsed_s": 22.0, "args": {}},
                            {"type": "tool_call", "tool": "submit_patch", "elapsed_s": 40.0, "args": {}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res = behavior_and_usage(folder, {"llm_calls": 2})
            self.assertTrue(res["usage_verified"])
            self.assertEqual(res["behavior"]["first_edit_tool_seconds"], 22.0)
            self.assertEqual(res["behavior"]["submit_seconds"], 40.0)

    def test_cli_plan_sft_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "train.jsonl"
            out = Path(tmp) / "layout.json"
            records = [
                {
                    "record_id": f"ep{i}:req1",
                    "episode_id": f"ep{i}",
                    "request_index": 1,
                    "input_ids": [1, 2, 3, 4, 5, 6],
                    "labels": [-100, -100, -100, 4, 5, 6],
                    "provenance": {},
                }
                for i in range(4)
            ]
            src.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            rc = cli_main(["plan-sft", str(src), "--mode", "balanced", "--updates", "2", "--cap", "64", "--coalesce", "--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
