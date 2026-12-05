# Engineering Retrospective: Debugging & Scaling a 31B SWE-Agent

This retrospective documents the six most impactful engineering bugs, negative results, and design lessons uncovered while post-training and evaluating **Gemma-4-31B-IT (4-bit QAT W4A16)** on repository-isolated **SWE-rebench** tasks under strict budget caps (480s / 28 tool calls / 32K context).

---

## 1. 1.51% Empty-Thought Boundary Mis-Supervision Caused Entry-Action Collapse

- **Symptom**: An early LoRA checkpoint immediately issued `git diff --check && git status` on 6/6 fresh entry probes (with 4/6 truncated outputs), regardless of the task.
- **Diagnosis**:
  - A paired BF16 vs. 4-bit QAT probe showed identical 6/6 collapse on both backends, ruling out quantization-only degradation.
  - Running a controlled 32-step single-variable loss-mask ablation (identical base, seed, batch order, and LR schedule) that masked only artificially inserted empty-thought control boundaries (`<|channel>thought\n<channel|>`, just **1,470 / 97,101 = 1.51%** of supervised tokens) restored entry actions from **6/6 Git checks to 6/6 valid exploration actions** and dropped truncations from **4/15 to 0/15**.
- **Takeaway**: Tiny percentages of mis-attributed special control tokens can dominate early policy gradients. Always verify exact token-boundary ownership (`model-generated stop tokens` vs. `host-injected tool payloads`) against raw forward generations.

---

## 2. Four Hidden Poisoning Modes in Converted External Trajectories

Mixing 125 converted third-party trajectories degraded task resolution and induced long repetition loops. Token- and lexical-level auditing over frozen `input_ids`/`labels` isolated four concrete failure modes:

1. **Broken lexical grounding after role splitting**: 14/155 `edit_file` actions referenced `old_string` snippets absent from the coder's visible history (13 remained inside analyzer observations that were omitted during handoff).
2. **Action–observation semantic mismatch**: 441 temporary script creations rewritten to `python -c` retained original editor stdout; 30 scripts relocated to `/tmp` still used `__file__` relative paths; 65 directory-listing actions collapsed onto an identical `find` command with conflicting observations; 69 `read_file` observations exceeded the runtime's 150-line cap.
3. **Supervision dilution**: Dedicated `edit_file`/`write_file` argument supervision dropped from **47.46% to 4.58%** of supervised tokens, overwhelmed by temporary script creation (**41.37%**) and verbose thought text (**32.29%**).
4. **Pipeline exit-code masking**: Commands piped to `| head` exited with code `0` even while printing `No such file` or `Is a directory` to stderr.

**Solution**: Switched to **Online Error-Correction (OEC)** trajectories collected in the exact target runtime, paired with **token-level loss masking** (preserving full multi-turn context while zeroing noisy/ungrounded assistant outputs, e.g., masking 52 noisy outputs / 7,389 tokens in Stage1 V3 Clean) and **request-level prefix views** so sequences stay faithful across context compactions.

---

## 3. Silent LoRA Fallback on Heterogeneous GPUs & Numerical Admission Gates

- **Symptom**: Moving the verified A800 `Stage2 V4 r20` adapter to a consumer **RTX 4090 (48GB)** produced zero startup errors and valid HTTP responses routed to the adapter name, yet behavior silently reverted to the base model.
- **Root Cause**: The 4090 `Gemma4ForCausalLM` runtime required explicit runtime alias keys; unmatched PEFT tensors were silently skipped without raising an exception.
- **Systemic Fix (`configs/protocols/lora-verification-v1.json`)**:
  1. **Offline FP32 gate (autocast & TF32 disabled)**: Enforce `stacked vs. concatenated r20` max-abs logits diff `< 1e-4` (measured `6.22e-5`), `r20 vs. safe_merge` `< 1e-4` (measured `5.89e-5`), and exact `BF16` reload (`0.0`).
  2. **Online in-process numerical probe**: Before any benchmark or rollout starts, query the live vLLM server on frozen prompts for both `base` and `adapter` and assert `adapter_effect > base_noise` (e.g., `1.87–2.00` vs. `0.12–0.19`), followed by an 8-way 31K-token warmup.
- **Cross-Host Throughput–Timeout Cliff (A800 `24/50` vs. RTX 4090 `14/50`)**:
  - Even after fixing the 4090 alias keys, running the identical 9-tool V4 r20 config at 8-way 32K concurrency showed a sharp cross-host drop (`24/50 → 14/50` strict; `25/50 → 18/50` functional).
  - Bucket-weighted latency profiling pinpointed the physical cause: 4090 memory bandwidth increased per-token end-to-end latency by **+23.9%** (`0.0643 → 0.0797 s/tok`, 82.8% peak KV usage, 15% fewer generated tokens within budget), doubling 480s timeouts (`9 → 19`). Among the 12 strict tasks lost on 4090, **9/12 timed out and 4 were already functionally resolved before timeout**. This directly motivated our 60-run minimalist harness optimization on 4090, which recovered performance back to `20, 19` strict / `22, 22` functional.

---

## 4. Root-Cause Audit of Offline Tree-GRPO Underperforming Stage2 SFT

Freezing `Stage2 V4 r20` (`24/50` strict on A800) and training an incremental `r4 → r24` via **AReaL offline tree-structured GRPO** (246 groups / 984 trajectories / 4.62M action tokens / 390 positive rewards / 50 updates) yielded `20/50` strict (`21/50` functional), trailing its parent.

Forensic shard-provenance auditing identified three concrete causes:
1. **Off-policy shard contamination**: **82 / 246 groups (33.3%, 328 trajectories)** originated from the original 4090 shard prior to the alias-key fix, injecting base-model rollouts into what was assumed to be on-policy V4 replay data.
2. **Sparse timeout-clipped rewards**: Hard 480s cutoffs assigned `0` reward to trajectories whose edits were functionally correct but timed out before `submit_patch`.
3. **Offline overfitting on small task pools**: 50 offline updates lost 6 previously solved tasks while gaining only 2.

**Next-step architecture**: Enforce the in-process numerical probe on every rollout worker shard, transition to synchronized on-policy updates, and incorporate process-level verification signals.

---

## 5. The Context Compaction Observability Gap

- Auditing raw model request payloads revealed a major logging blind spot: while SDK event logs reported **0 compactions**, **40 / 50** evaluation tasks had actually undergone `For context` history summarization.
- Across 891 isolated development traces (452 compaction transitions), **234 compactions dropped the most recent targeted pytest receipt**, and **193 erased failing test nodes** (only 5 summaries retained at least one full failing node ID).
- Similarly, in an earlier multi-agent setup (`Analyzer + Coder`), HTTP-level inspection showed the handoff summarizer dropped a **28,611-character** analyzer tool payload down to 7,379 characters. Consolidating to a **single disciplined 6-tool agent** with `/tmp/last-pytest.log` persistence eliminated handoff loss and stabilized performance.

---

## 6. Model–Harness Co-Design & False-Green Self-Tests (60 Controlled Runs)

- **Heavy tools hurt under tight budgets**: Packaging pytest receipts as a native skill expanded the toolset (`6 → 10`) and added **+881 prompt tokens**; the model invoked the skill script **0 times** across 50 tasks and dropped to `17/50` strict.
- **Minimalist intervention wins**: Keeping the original 6 tools and adding only **+98 tokens** (`pytest-direct-patch`: drafting replacements directly inside `edit_file` + redirecting pytest logs to `/tmp/last-pytest.log` while echoing tail output and true exit code) improved repeated RTX 4090 runs from `16 / 17 / 19` strict (`19 / 21 / 20` functional) to **`20 / 19` strict (`22 / 22` functional, 17 common strict passes)**.
- **Three-version replay audit**: Replaying agent self-checks against `stock`, `agent patch`, and `reference patch` exposed widespread false-green signals—targeted test files passing identically on stock and patched code, or reproducer scripts catching `KeyError` and exiting `0`.
- **Production deployment lesson (LoRA inference tax)**: Unmerged dynamic LoRA adds 10–25% decode latency under fixed wall-clock caps. Because our `safe_merge` path is verified to `< 6e-5` FP32 logits error, single-adapter production deployment (e.g., single **RTX 5090 32GB**) should always merge weights before 4-bit re-quantization to recover both VRAM headroom and throughput.
