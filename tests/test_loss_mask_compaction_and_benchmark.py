"""Tests for loss-mask sanitization, compaction observability audit, serving benchmark, Verified10, and examples CLI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_swe_agent.cli import main as cli_main
from gemma4_swe_agent.evaluation.compaction_audit import (
    audit_request_sequence,
    extract_compaction_summary,
    extract_latest_targeted_pytest,
)
from gemma4_swe_agent.evaluation.isolation import assert_manifest_isolation, resolve_default_registry
from gemma4_swe_agent.serving.benchmark import (
    compute_lora_decode_tax,
    compute_serving_summary,
    run_concurrency_benchmark,
)
from gemma4_swe_agent.training.loss_mask import (
    audit_supervision_boundaries,
    mask_empty_thought_boundaries,
    mask_noisy_spans,
)
from gemma4_swe_agent.training.policy_ce import IGNORE_INDEX


class TestLossMaskCompactionAndBenchmark(unittest.TestCase):
    def test_empty_thought_boundary_masking_and_boundary_audit(self) -> None:
        empty_thought = [900, 901, 902]
        row = {
            "record_id": "ep1:req1",
            "input_ids": [1, 2, 900, 901, 902, 10, 11, 12],
            "labels": [IGNORE_INDEX, IGNORE_INDEX, 900, 901, 902, 10, 11, 12],
        }
        before_audit = audit_supervision_boundaries([row], forbidden_supervised_patterns=[empty_thought])
        self.assertFalse(before_audit["passed"])

        cleaned, report = mask_empty_thought_boundaries([row], empty_thought)
        self.assertEqual(report["masked_tokens"], 3)
        self.assertEqual(report["after_supervised_tokens"], 3)
        self.assertEqual(report["masked_occurrences"], 1)
        self.assertEqual(cleaned[0]["input_ids"], row["input_ids"])

        after_audit = audit_supervision_boundaries(cleaned, forbidden_supervised_patterns=[empty_thought])
        self.assertTrue(after_audit["passed"])

        # Noisy assistant turn span masking preserves input_ids while zeroing labels
        noisy_cleaned, receipt = mask_noisy_spans(cleaned[0], [(5, 7)])
        self.assertEqual(receipt["masked_tokens"], 2)
        self.assertEqual(receipt["after_supervised_tokens"], 1)
        self.assertEqual(noisy_cleaned["input_ids"], row["input_ids"])

    def test_compaction_audit_detects_observability_gap_and_dropped_pytest_node(self) -> None:
        requests = json.loads((REPO_ROOT / "examples/sample_requests.json").read_text(encoding="utf-8"))
        self.assertIsNone(extract_compaction_summary(requests[0]["messages"]))
        self.assertIsNotNone(extract_compaction_summary(requests[1]["messages"]))

        latest = extract_latest_targeted_pytest(requests[0]["messages"])
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest["exit_code"], 1)
        self.assertEqual(latest["failed_nodes"], ["tests/test_parser.py::test_empty_header"])

        audit = audit_request_sequence(requests, sdk_reported_compactions=0)
        self.assertTrue(audit["observability_gap_detected"])
        self.assertEqual(audit["actual_compactions_detected"], 1)
        self.assertEqual(audit["latest_receipt_removed"], 1)
        self.assertEqual(audit["removed_with_failed_nodes"], 1)
        self.assertEqual(audit["summary_retained_failed_node"], 0)

    def test_serving_benchmark_and_lora_decode_tax(self) -> None:
        tax = compute_lora_decode_tax(base_decode_tps=42.56, lora_decode_tps=34.34)
        self.assertAlmostEqual(tax["lora_decode_tax_pct"], 19.31, places=1)
        self.assertAlmostEqual(tax["safe_merge_speedup_pct"], 23.94, places=1)

        summary = compute_serving_summary(
            [
                {"ttft_s": 1.0, "total_s": 9.0, "output_tokens": 256},
                {"ttft_s": 1.2, "total_s": 9.2, "output_tokens": 256},
            ],
            wall_seconds=9.5,
            model="stage2_v4_r20",
            prompt_tokens=2048,
            concurrency=2,
            max_tokens=256,
        )
        self.assertEqual(summary["completed_requests"], 2)
        self.assertAlmostEqual(summary["ttft_mean_s"], 1.1, places=3)
        self.assertGreater(summary["per_stream_decode_tps"], 30.0)

        def fake_stream(_url: str, _model: str, _prompt: str, max_tokens: int, _timeout: float) -> dict:
            return {"ttft_s": 0.5, "total_s": 2.5, "output_tokens": max_tokens}

        bench = run_concurrency_benchmark(
            base_url="http://127.0.0.1:8000",
            model="stage2_v4_r20",
            prompt_tokens=128,
            concurrency=2,
            max_tokens=64,
            stream_fn=fake_stream,
        )
        self.assertEqual(bench["completed_requests"], 2)
        self.assertEqual(bench["total_output_tokens"], 128)

    def test_verified10_registered_in_holdouts_and_all_examples_cli_run(self) -> None:
        reg = resolve_default_registry()
        self.assertTrue(reg.is_file())
        # django/django from Verified10 must now be blocked fail-closed
        with tempfile.TemporaryDirectory() as tmp:
            leaked = Path(tmp) / "django_leak.json"
            leaked.write_text(json.dumps([{"repo": "django/django", "instance_id": "django__django-99999"}]), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "EVALUATION_DATA_OVERLAP"):
                assert_manifest_isolation(leaked)

        # Verify all 4 offline README example commands execute with exit code 0
        self.assertEqual(cli_main(["check-isolation", str(REPO_ROOT / "examples/sample_manifest.jsonl")]), 0)
        self.assertEqual(
            cli_main(
                [
                    "plan-sft",
                    str(REPO_ROOT / "examples/sample_train_records.jsonl"),
                    "--coalesce",
                    "--mode",
                    "balanced",
                    "--updates",
                    "2",
                ]
            ),
            0,
        )
        self.assertEqual(
            cli_main(
                [
                    "reduce-eval",
                    str(REPO_ROOT / "examples/sample_eval_results.json"),
                    "--manifest",
                    str(REPO_ROOT / "examples/sample_cohort.json"),
                ]
            ),
            0,
        )
        self.assertEqual(
            cli_main(["audit-compaction", str(REPO_ROOT / "examples/sample_requests.json"), "--sdk-reported", "0"]),
            0,
        )


if __name__ == "__main__":
    unittest.main()
