# Architecture & Module Guide

`gemma4-swe-agent` is structured as a zero-dependency-core Python package (`src/gemma4_swe_agent/`) with optional GPU training (`[train]`) and serving (`[serve]`) extras. Every planning, verification, routing, tree-compression, and evaluation invariant can be tested and audited offline on CPU without downloading 31B model weights.

## Package Layout

```text
src/gemma4_swe_agent/
├── cli.py                        # Unified CLI (`gemma4-swe`)
├── training/
│   ├── policy_ce.py              # Pooled assistant-token CE (1/N over full update), bin packing & layout binding digests
│   ├── prefix_coalesce.py        # Exact native prefix chain fusion without double supervision across compactions
│   ├── loss_mask.py              # Empty-thought control boundary masking, noisy-span zeroing, supervision boundary auditor
│   ├── lr_schedule.py            # Update-indexed linear warmup + cosine decay schedule
│   ├── packed_attention.py       # Block-diagonal full + sliding-window causal attention masks & packed runtime helpers
│   ├── progressive_lora.py       # Frozen-parent check, exact rank-additive concatenation (r16+r4->r20), meta-shell export
│   └── train_loop.py             # Gate-enforced single-epoch progressive SFT training loop
├── serving/
│   ├── safetensors_io.py         # Pure-Python binary safetensors reader/writer with round-trip verification
│   ├── vllm_export.py            # Gemma-4 tied full-attention `k_proj -> v_proj` LoRA mirroring for packed-QKV vLLM
│   ├── alias_repair.py           # Heterogeneous runtime alias key mirroring (`.language_model.layers.` -> `.self_decoder.decoder_layers.`)
│   ├── numerical_probe.py        # Live in-process vLLM interleaved `base / base / adapter / base` logprobs gate
│   ├── fp32_verification.py      # Offline FP32 logits (< 1e-4), FP32 RoPE cast preservation, buffer & safetensors audits
│   └── benchmark.py              # Concurrent cold-prefill streaming benchmark client & LoRA decode-tax calculator
├── oec/
│   ├── diagnostics.py            # Trace message replay, line/12-gram repetition detector, reference NLL
│   ├── policy.py                 # Observed student error classification, read-only grep filter, takeover policy, repetition gate
│   └── budget.py                 # Student-aligned teacher wall/agent/tool/turn budget & monotonic deadline enforcement
├── rl/
│   ├── token_tree.py             # Token-identical prefix `TokenTree`, DFS preorder linearization, full & sliding tree masks
│   └── grpo.py                   # Strict-binary group advantage normalization, thinking-budget forced-stop mask, PPO/GRPO clipping
└── evaluation/
    ├── isolation.py              # Fail-closed repository, task, project-slug, and patch-SHA holdout isolation gate
    ├── metrics.py                # Strict vs. functional dual-metric paired reduction & trace usage cross-verification
    └── compaction_audit.py       # Raw request `For context:` compaction detector & dropped pytest failure-node auditor
```

## End-to-End Verification Gates

| Stage | Module / CLI | Invariant Enforced |
|---|---|---|
| 1. Holdout Isolation | `gemma4-swe check-isolation` | Zero overlap on task IDs, normalized repos, conservative project slugs, and patch SHA-256 against SHA-pinned holdout manifests. |
| 2. OEC Data Flywheel | `oec.policy` / `oec.budget` | Student-to-expert takeover triggers only on authentic tool/test failures (excluding benign `grep`/`diff` exit-1) or repetition/budget boundaries; student error turns remain masked context. |
| 3. Loss-Mask Cleaning | `training.loss_mask` | Masks empty-thought control boundaries and audited noisy assistant spans (`-100`) without altering multi-turn context `input_ids`. |
| 4. SFT Planning | `gemma4-swe plan-sft` | Exact native prefix chains avoid double supervision; intact records are packed with a single pooled denominator `1 / N_update` and deterministic SHA-256 layout binding. |
| 5. Progressive LoRA | `training.progressive_lora` | Frozen parent weights remain byte-identical with zero gradients; rank-additive concatenation (`r16 + r4 -> r20`) is verified via factorized random projection without dense 31B deltas. |
| 6. Offline FP32 Gate | `serving.fp32_verification` | Full-FP32 (no autocast/TF32) `stacked vs. r20` and `r20 vs. safe_merge` max-abs logits diff `< 1e-4`; exact tensor & buffer audit across BF16 round-trips. |
| 7. vLLM Serving Gate | `gemma4-swe export-vllm-kv`, `add-runtime-aliases`, `probe-vllm`, `bench-serving` | Mirrors tied `k_proj -> v_proj` and runtime decoder aliases; live in-process `(base, base, adapter, base)` probe proves `adapter_effect > max(1e-5, 5 * base_repeat_noise)` and measures cold-prefill LoRA decode tax. |
| 8. Compaction Audit | `gemma4-swe audit-compaction` | Detects silent `For context:` summaries in raw HTTP requests when SDK logs report zero compactions and counts dropped failing pytest nodes. |
| 9. Dual-Metric Eval | `gemma4-swe reduce-eval` | Reports both Functional (`resolved=True`) and Strict (functional + explicit `submit_patch` + zero agent errors + within 480s/510s caps) with token usage cross-checked across logs. |
| 10. Repo Hygiene | `scripts/audit_repo_hygiene.py` | Fails CI if local host paths or credentials enter the repository. |
