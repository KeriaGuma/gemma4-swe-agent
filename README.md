# Gemma-4-31B SWE-Agent: Post-Training, Serving Verification & Controlled Evaluation

[English](README.md) | [中文说明](README_zh.md)

An end-to-end systems and post-training project for building a **budget-constrained 31B autonomous software engineering (SWE) agent** on **Gemma-4-31B-IT (4-bit QAT W4A16)**. Under strict runtime constraints (**8-minute wall-clock / 28 tool calls / 32K context / Pass@1**), the pipeline combines **repository-isolated SWE-rebench evaluation**, **Online Error-Correction (OEC) data flywheels**, **single-GPU progressive LoRA**, **vLLM numerical serving gates**, and **60 controlled model–harness ablations** on a **single consumer RTX 4090 (48GB)**.

---

## Key Results

- **+12 pp Pass@1 Strict Resolve Rate on SWE-rebench (`36% → 48%`)**: On a repo-isolated 50-task / 37-repo subset of `nebius/SWE-rebench-leaderboard` (`Lite50 v2`, >50% multi-file patches), single-GPU progressive LoRA (`Stage2 V4`, frozen `r16` + incremental `r4 → r20`, 406 tasks / 78K supervised tokens) lifts 4-bit 31B strict resolution from **18/50 (36%)** to **24/50 (48%)**, functional resolution from **38% → 50% (25/50)**, and cuts timeouts from **28% → 18%**—surpassing the independent full-precision SWE-rebench reference (~41.6%) under much tighter wall-clock and tool budgets.
- **Consumer-GPU Deployment & Serving Gate**: Deployed 4-bit QAT 31B + LoRA for 32K-context concurrent vLLM serving on a **single consumer RTX 4090 (48GB)**, resolving silent `Gemma4ForCausalLM` LoRA key-mismatch fallback with an automated **FP32 logits gate (`max_abs < 1e-4`)** and **in-process `base vs. adapter` numerical probes**.
- **60 Controlled Harness Ablations**: Demonstrated that heavy native skills (+881 tokens, 6 → 10 tools) triggered **0 times** and hurt strict resolution, whereas a minimal **+98-token** direct-edit + exit-code-preserving pytest receipt (`pytest-direct-patch`) stabilized repeated 4090 runs from `16–19 / 19–21` to **`20, 19 / 22, 22`** (17 common strict passes across two runs).

---

## System Architecture

```mermaid
flowchart TD
    A["Repo-Isolated SWE-rebench Split<br/>(37 Repos / 50 Tasks + Isolation Gate)"] --> B["8-Way Concurrent Sandbox Rollout<br/>(vLLM + 480s / 28-Tool / 32K Cap)"]
    B --> C["Failure Capture & OEC Flywheel<br/>(Teacher Takeover + Token Loss Mask)"]
    C --> D["Single-GPU Progressive LoRA<br/>(Frozen Stage1 r16 + Incremental r4 = r20)"]
    C --> E["RL & Rejection-Sampling Ablations<br/>(Sampling-SFT-100 & AReaL Tree-GRPO r24)"]
    D --> F["LoRA Numerical & Serving Gate<br/>(FP32 Logits < 1e-4 / BF16 Reload / Live Probe)"]
    E --> F
    F --> G["Controlled Harness Ablation on RTX 4090<br/>(60 Runs / 51 Configs + Matched-Seed Probes)"]
    G --> H["Dual-Metric Independent Grader<br/>(Strict vs Functional + SHA-256 Audit)"]
```

---

## Benchmarks & Controlled Ablations

### 1. Post-Training Ablations (Single NVIDIA A800-80GB, `SWE-rebench Lite50 v2`, 8-way concurrency, 480s cap)

![Post-Training Ablations on SWE-rebench Lite50 v2](docs/assets/post_training_ablations.svg)

| Model Variant | Training Data & Recipe | LoRA Rank | Strict (Pass@1) | Functional | Explicit Submits | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| Base Baseline | No LoRA (`gemma-4-31b-it-qat-w4a16-ct`) | — | 18/50 (36%) | 19/50 (38%) | 37 | 14 |
| Stage1 OEC Mix V3 Clean | OEC + Token Loss Mask cleaning (312 tasks / 133K tokens) | r16 | 18/50 (36%) | 20/50 (40%) | — | 12 |
| **Stage2 V4 (Best)** | **Frozen V3 r16 + incremental r4 (406 tasks / 78.2K tokens, 32 updates)** | **r20** | **24/50 (48%)** | **25/50 (50%)** | **43** | **9** |
| Sampling-SFT-100 | Frozen V4 r20 + incremental r4 (100 episodes / 25.7K tokens) | r24 | 20/50 (40%) | 21/50 (42%) | 42 | 13 |
| Offline Tree-GRPO | AReaL tree adapter, frozen V4 r20 + r4 (246 groups / 984 trajectories / 4.62M tokens) | r24 | 20/50 (40%) | 21/50 (42%) | 41 | 11 |

> *Naming note*: `V1`–`V2` were early exploratory runs and external-trajectory audits (documented in [`docs/technical-retrospective.md`](docs/technical-retrospective.md)); `Stage1 V3 Clean` (`r16`) and `Stage2 V4` (`r20`) represent the frozen two-stage progressive LoRA mainline. See [`results/post_training_ablations.json`](results/post_training_ablations.json) for full metadata (including supplementary `Verified10` checks against [`eval/verified10_manifest.json`](eval/verified10_manifest.json)) and [`docs/technical-retrospective.md`](docs/technical-retrospective.md) for the root-cause audit of offline GRPO (82/246 groups from a heterogeneous 4090 shard suffered silent LoRA fallback prior to alias key repair).

### 2. Cross-Host Latency Gap & Model–Harness Co-Design (Single RTX 4090 48GB, Fixed Stage2 V4 r20, 60 runs / 51 configs)

Migrating the identical 9-tool V4 r20 config from A800 to a single consumer RTX 4090 (48GB) at 8-way 32K concurrency increased bucket-weighted per-token latency by **+23.9%** (`0.0643 → 0.0797 s/tok`, 82.8% peak KV usage), doubling 480s timeouts (`9 → 19`) and dropping strict resolution from `24/50` to **`14/50`** (9/12 lost tasks timed out; 4 were functionally fixed prior to timeout). Trimming redundant graph tools (`9 → 6`) and executing 60 controlled harness ablations recovered 4090 performance back to **`20, 19` strict / `22, 22` functional**:

| Harness Configuration (RTX 4090 48GB) | First-Request Delta | Strict (50 tasks) | Functional (50 tasks) | Timeouts | Repeat Stability |
|---|---:|---:|---:|---:|---|
| Original 9-Tool Config (same as A800 24/50) | — | 14 | 18 | 19 | +23.9% slower/tok vs A800 |
| 6-Tool Baseline (3 runs) | +0 tokens | 16 / 17 / 19 | 19 / 21 / 20 | 17 / 17 / 16 | 12 common strict |
| Native `pytest-receipt` Skill (10 tools) | +881 tokens | 17 | 20 | 14 | 0 script invocations |
| Lightweight Pytest Receipt Shell (2 runs) | +98 tokens | 19 / 18 | 21 / 20 | 11 / 20 | 16 common strict |
| **`pytest-direct-patch` (2 runs)** | **+98 tokens** | **20 / 19** | **22 / 22** | **14 / 16** | **17 common strict** |

> See [`results/harness_4090_ablations.json`](results/harness_4090_ablations.json) and frozen configs under [`configs/agent/`](configs/agent/).

### 3. Single-Card Consumer-GPU Serving Profile (RTX 4090 48GB: Concurrency & LoRA Latency Tax)

![Single RTX 4090 48GB Serving Profile](docs/assets/rtx4090_serving_profile.svg)

Measured on a single consumer RTX 4090 (48GB) with cold-prefill 256-token streaming (`Gemma4ForCausalLM` text-only weights take **`18.54 GiB`** without LoRA / **`19.04 GiB`** with dynamic `r20` LoRA; 1 full 32K BF16 KV stream takes **`~9.53 GiB`**):

| Serving Mode | Context | Concurrency | Mean TTFT | Decode / Stream | System Output | Peak KV Cache |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic LoRA (`V4 r20`) | 2K / 16K / 30.5K | **1** | 0.92s / 9.25s / 20.19s | **34.3 / 32.2 / 30.3 tok/s** | 30.2 / 14.8 / 8.9 tok/s | 4.4% / 37.4% / 40.3% |
| Dynamic LoRA (`V4 r20`) | 16K | **4 / 8** | 27.82s / 49.19s | 18.0 / **10.3 tok/s** | 22.0 / 21.4 tok/s | 65.2% / **95.8%** |
| **No LoRA (`safe_merge` equiv.)** | **2K / 16K / 30.5K** | **1** | **0.87s / 8.70s / 19.24s** | **42.6 / 38.5 / 36.5 tok/s** | 36.7 / 16.6 / 9.7 tok/s | 4.6% / 39.0% / 41.9% |

- **Real-world private deployment vs. batch eval**: Under 1-stream usage, a merged 4-bit 31B model sustains **36.5–42.6 tok/s** up to 30.5K context (`~29.6 GiB` total for weights + 32K BF16 KV → fits natively on a **single RTX 5090 32GB**; RTX 4090 24GB fits ~12K BF16 KV or ~24K with FP8 KV). Dynamic LoRA incurs a measured **16.3%–19.3% single-stream decode tax** (`+19.4%–23.9%` speedup after `safe_merge`). Under 8-way 16K batch eval concurrency, KV capacity saturates (**95.8%–99.7%**, causing request queuing and 5.3× higher TTFT), explaining the cross-host timeout cliff on 4090. See [`results/rtx4090_serving_benchmark.json`](results/rtx4090_serving_benchmark.json).

---

## Repository Layout

```text
gemma4-swe-agent/
├── pyproject.toml                             # Package metadata, optional [train]/[serve]/[dev] extras, `gemma4-swe` CLI
├── .github/workflows/ci.yml                   # Automated ruff + pytest + example CLI + repo hygiene CI (Python 3.10–3.12)
├── src/gemma4_swe_agent/
│   ├── cli.py                                 # Unified CLI (`check-isolation`, `reduce-eval`, `audit-compaction`, `export-vllm-kv`, `add-runtime-aliases`, `probe-vllm`, `bench-serving`, `plan-sft`)
│   ├── training/                              # Pooled token-CE packing, prefix coalescing, empty-thought/noisy loss-mask cleaning, LR schedule, packed attention, progressive LoRA concat/meta-shell export
│   ├── serving/                               # Pure-Python safetensors I/O, Gemma-4 K->V vLLM export, 4090 alias repair, live numerical probe, FP32 verification, concurrency benchmark
│   ├── oec/                                   # Online Error-Correction takeover policy, benign search filter, repetition gate, budget alignment
│   ├── rl/                                    # Prefix-sharing TokenTree, sliding-window tree masks, group advantages, thinking-budget stop mask, GRPO clipping
│   └── evaluation/                            # Fail-closed repo/task/slug/patch isolation gate, strict/functional paired reducer, context-compaction observability auditor
├── configs/
│   ├── agent/                                 # Frozen pytest-direct-patch agent config & system prompt
│   ├── protocols/                             # Full FP32 logits (<1e-4) & rollout budget/sampling protocols
│   └── serving/vllm-rtx4090.sh                # Single-GPU RTX 4090/5090 vLLM serving launch template
├── eval/                                      # Standalone CLI wrappers + SHA-256-pinned Lite50 v2 & Verified10 holdout manifests
├── examples/                                  # Minimal runnable JSON/JSONL fixtures for immediate offline CLI verification
├── results/                                   # Frozen A800 post-training, RTX 4090 harness, and serving benchmark JSONs
├── scripts/
│   ├── audit_repo_hygiene.py                  # Automated sanitization & secret/leak audit gate
│   └── render_charts.py                       # Regenerates docs/assets/*.svg directly from results/*.json
├── tests/                                     # Offline zero-GPU unit test suite (compatible with unittest & pytest)
└── docs/
    ├── assets/                                # Generated SVG benchmark charts
    ├── architecture.md                        # Module map and end-to-end verification gates
    └── technical-retrospective.md             # Deep engineering postmortem & key lessons
```

---

## Installation & Quick Verification

Core verification, planning, adapter mirroring, and evaluation utilities require **only the Python 3.10+ standard library**:

```bash
# Editable install (optional GPU extras: .[train], .[serve], .[dev])
pip install -e .

# Run the full offline unit test suite (zero GPU required)
python3 -m unittest discover -s tests -v
# or with pytest:
pytest -v

# Audit repository hygiene (no local host paths or credentials)
python3 scripts/audit_repo_hygiene.py
```

### Runnable Offline CLI Examples

Every command below runs out-of-the-box against the bundled [`examples/`](examples/) fixtures:

```bash
# 1. Fail-closed repository/task/patch isolation gate (checks both Lite50 v2 & Verified10 holdouts)
gemma4-swe check-isolation examples/sample_manifest.jsonl
# (Standalone wrapper also works without installing the package)
python3 eval/assert_eval_isolation.py examples/sample_manifest.jsonl

# 2. Exact prefix coalescing & token-balanced SFT update planning
gemma4-swe plan-sft examples/sample_train_records.jsonl --coalesce --mode balanced --updates 2

# 3. Compute strict vs. functional paired evaluation summaries
gemma4-swe reduce-eval examples/sample_eval_results.json --manifest examples/sample_cohort.json

# 4. Audit raw LLM requests for silent context compactions & dropped failing pytest nodes
gemma4-swe audit-compaction examples/sample_requests.json --sdk-reported 0
```

### Live GPU Serving & Adapter Workflows

```bash
# Export Gemma-4 tied K->V LoRA for vLLM packed QKV and add heterogeneous runtime aliases
gemma4-swe export-vllm-kv --source ./adapter-r20 --output ./adapter-vllm --model-config ./config.json
gemma4-swe add-runtime-aliases --source ./adapter-vllm --output ./adapter-aliased

# Launch vLLM on a single RTX 4090 (48GB) / RTX 5090 (32GB)
MODEL_DIR=/path/to/gemma-4-31b-it-qat-w4a16-ct ADAPTER_DIR=./adapter-aliased bash configs/serving/vllm-rtx4090.sh

# Run live in-process vLLM numerical gate (catches silent LoRA fallback) & cold-prefill benchmark
gemma4-swe probe-vllm --base-url http://127.0.0.1:8000 --base-model base-qat --adapter-model stage2_v4_r20
gemma4-swe bench-serving --base-url http://127.0.0.1:8000 --model stage2_v4_r20 --prompt-tokens 16384 --concurrency 1
```

See [`docs/architecture.md`](docs/architecture.md) for the complete module map and verification invariants.

---

## Weights, Data & Licensing

- **Code & Configs**: Released under the [MIT License](LICENSE).
- **Model Weights**: This repository distributes the complete training, verification, serving-gate, and evaluation codebase plus frozen benchmark artifacts—not base or adapter weight binaries. Base checkpoints (`gemma-4-31b-it-qat-w4a16-ct`) are subject to the Gemma Terms of Use.
- **Evaluation Metadata**: Holdout task manifests under [`eval/`](eval/) pin public revision metadata only (`nebius/SWE-rebench-leaderboard` under `CC-BY-4.0`, and `SWE-bench/SWE-bench_Verified`).

---

## Engineering Highlights

Read [`docs/technical-retrospective.md`](docs/technical-retrospective.md) for detailed case studies on:
1. **1.51% Empty-Thought Boundary Mis-Supervision**: How masking 1,470 empty-thought control tokens reversed a 6/6 catastrophic entry-action collapse.
2. **External Trajectory Poisoning Audit**: Diagnosing broken `old_string` context splits, action/observation mismatches, and edit-supervision dilution (`47.46% → 4.58%`).
3. **Silent LoRA Fallback on RTX 4090**: Catching unmapped `Gemma4ForCausalLM` runtime keys via in-process `base vs. adapter` numerical probes and FP32 logits gates.
4. **Context Compaction Observability Gap**: Discovering that 40/50 tasks triggered history compaction (erasing 193 recent failing pytest receipts across 891 dev traces) while SDK event logs reported 0 compactions.
5. **False-Green Self-Tests & LoRA Inference Tax**: Three-version replay verification (`stock / agent / reference`) and why production single-adapter deployment should `safe_merge` before quantization.
