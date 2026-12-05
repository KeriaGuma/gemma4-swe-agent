"""Unified CLI entrypoint (`gemma4-swe`) for evaluation gating, adapter export, serving probes, and SFT planning."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from gemma4_swe_agent.evaluation.compaction_audit import audit_request_sequence
from gemma4_swe_agent.evaluation.isolation import assert_manifest_isolation, resolve_default_registry
from gemma4_swe_agent.evaluation.metrics import reduce_results
from gemma4_swe_agent.serving.alias_repair import add_runtime_aliases
from gemma4_swe_agent.serving.benchmark import run_concurrency_benchmark
from gemma4_swe_agent.serving.numerical_probe import run_live_numerical_gate
from gemma4_swe_agent.serving.vllm_export import export_vllm_kv_mirror
from gemma4_swe_agent.training.policy_ce import (
    binding_digest,
    plan_balanced_training,
    plan_fixed_update_training,
    plan_training,
)
from gemma4_swe_agent.training.prefix_coalesce import coalesce_exact_prefixes


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemma4-swe",
        description="Gemma-4-31B SWE-Agent post-training, serving verification, and evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_iso = sub.add_parser("check-isolation", help="Run fail-closed repo/task/patch isolation gate.")
    p_iso.add_argument("manifest", type=Path, help="Candidate manifest (.json or .jsonl)")
    p_iso.add_argument("--registry", type=Path, default=None)

    p_red = sub.add_parser("reduce-eval", help="Compute strict vs. functional paired evaluation metrics.")
    p_red.add_argument("results", type=Path, help="JSON list of evaluation arm records")
    p_red.add_argument("--manifest", type=Path, required=True, help="Cohort manifest JSON with `tasks`")

    p_kv = sub.add_parser("export-vllm-kv", help="Mirror Gemma-4 full-attention k_proj LoRA to v_proj.")
    p_kv.add_argument("--source", type=Path, required=True)
    p_kv.add_argument("--output", type=Path, required=True)
    p_kv.add_argument("--model-config", type=Path, required=True)
    p_kv.add_argument("--expected-full-layers", type=int, default=None)

    p_alias = sub.add_parser("add-runtime-aliases", help="Mirror LoRA keys for heterogeneous vLLM runtimes.")
    p_alias.add_argument("--source", type=Path, required=True)
    p_alias.add_argument("--output", type=Path, required=True)
    p_alias.add_argument("--expected-source-sha", type=str, default=None)

    p_probe = sub.add_parser("probe-vllm", help="Run live in-process base/adapter/base numerical serving gate.")
    p_probe.add_argument("--base-url", type=str, required=True, help="e.g. http://127.0.0.1:8000")
    p_probe.add_argument("--base-model", type=str, required=True)
    p_probe.add_argument("--adapter-model", type=str, required=True)
    p_probe.add_argument("--logprobs", type=int, default=20)
    p_probe.add_argument("--seed", type=int, default=42)

    p_plan = sub.add_parser("plan-sft", help="Coalesce exact prefixes and plan pooled-CE packed updates.")
    p_plan.add_argument("records", type=Path, help="Encoded training records (.jsonl)")
    p_plan.add_argument("--mode", choices=("balanced", "fixed", "epoch"), default="balanced")
    p_plan.add_argument("--updates", type=int, default=32)
    p_plan.add_argument("--records-per-update", type=int, default=4)
    p_plan.add_argument("--cap", type=int, default=24576)
    p_plan.add_argument("--seed", type=int, default=42)
    p_plan.add_argument("--coalesce", action="store_true", help="Run exact native prefix coalescing first")
    p_plan.add_argument("--output", type=Path, default=None, help="Optional output layout JSON path")

    p_cmp = sub.add_parser("audit-compaction", help="Audit raw LLM requests for silent context compactions.")
    p_cmp.add_argument("requests", type=Path, help="JSON list of chronological raw LLM request payloads")
    p_cmp.add_argument("--sdk-reported", type=int, default=0, help="Compaction count reported by SDK logs")

    p_bench = sub.add_parser("bench-serving", help="Run concurrent cold-prefill streaming benchmark against vLLM.")
    p_bench.add_argument("--base-url", type=str, required=True)
    p_bench.add_argument("--model", type=str, required=True)
    p_bench.add_argument("--prompt-tokens", type=int, default=2048)
    p_bench.add_argument("--concurrency", type=int, default=1)
    p_bench.add_argument("--max-tokens", type=int, default=256)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-isolation":
        reg = resolve_default_registry() if args.registry is None else args.registry
        result = assert_manifest_isolation(args.manifest, registry_path=reg)
    elif args.command == "reduce-eval":
        rows = json.loads(args.results.read_text(encoding="utf-8"))
        cohort = json.loads(args.manifest.read_text(encoding="utf-8"))
        instance_ids = [task["instance_id"] for task in cohort["tasks"]]
        result = reduce_results(rows, instance_ids)
    elif args.command == "export-vllm-kv":
        result = export_vllm_kv_mirror(
            args.source,
            args.output,
            args.model_config,
            expected_full_layers=args.expected_full_layers,
        )
    elif args.command == "add-runtime-aliases":
        result = add_runtime_aliases(
            args.source,
            args.output,
            expected_source_sha256=args.expected_source_sha,
        )
    elif args.command == "probe-vllm":
        result = run_live_numerical_gate(
            base_url=args.base_url,
            base_model=args.base_model,
            adapter_model=args.adapter_model,
            logprobs=args.logprobs,
            seed=args.seed,
        )
        if not result["passed"]:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2
    elif args.command == "plan-sft":
        rows = _load_jsonl(args.records)
        if args.coalesce:
            rows = coalesce_exact_prefixes(rows)
        if args.mode == "balanced":
            layout = plan_balanced_training(rows, updates=args.updates, cap=args.cap, seed=args.seed)
        elif args.mode == "fixed":
            layout = plan_fixed_update_training(rows, updates=args.updates, cap=args.cap, seed=args.seed)
        else:
            layout = plan_training(rows, epochs=1, records_per_update=args.records_per_update, cap=args.cap, seed=args.seed)
        if args.output is not None:
            args.output.write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result = {
            "records": len(rows),
            "updates": len(layout["groups"]),
            "total_supervised_tokens": sum(g["supervised_tokens"] for g in layout["groups"]),
            "dataset_binding_sha256": binding_digest(rows),
            "layout_binding_sha256": binding_digest(layout),
            "output": str(args.output) if args.output else None,
        }
    elif args.command == "audit-compaction":
        requests_doc = json.loads(args.requests.read_text(encoding="utf-8"))
        result = audit_request_sequence(requests_doc, sdk_reported_compactions=args.sdk_reported)
    elif args.command == "bench-serving":
        result = run_concurrency_benchmark(
            base_url=args.base_url,
            model=args.model,
            prompt_tokens=args.prompt_tokens,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
