# Gemma-4-31B SWE-Agent：面向受限预算的后训练、推理校验与受控评测系统

[English](README.md) | [中文说明](README_zh.md)

面向强时间与工具预算约束（**8 分钟墙钟 / 28 次工具调用 / 32K 上下文 / Pass@1**）的开源 31B 代码修复 Agent 端到端系统工程项目。本项目基于 **Gemma-4-31B-IT (4-bit QAT W4A16)** 构建了完整的 **SWE-rebench 仓库级防泄露评测 → 在线纠错数据飞轮（OEC）与单卡渐进后训练 → vLLM 数值校验门禁 → 单卡消费级 RTX 4090（48GB）60 轮 Model–Harness 受控消融** 技术闭环。

---

## 核心成果

- **SWE-rebench Pass@1 严格解决率 +12 pp（`36% → 48%`）**：在来自防污染动态基准 `nebius/SWE-rebench-leaderboard` 的 37 个隔离仓库 / 50 题验证集（`Lite50 v2`，过半为多文件修改）上，单卡 A800 渐进 LoRA（`Stage2 V4`：冻结 `r16` + 增量 `r4 → r20`，406 题 / 78K 监督 Token）将 4-bit 31B 严格解决率从 **18/50（36%）提升至 24/50（48%）**，功能通过率从 **38% 提升至 50%（25/50）**，超时率从 **28% 降至 18%**，在严苛预算下超越该基准全精度基线参考水平（~41.6%）。
- **单卡消费级显卡部署与数值门禁**：在 **单卡消费级 RTX 4090（48GB）** 上打通 4-bit QAT 31B + LoRA 的 32K 长上下文并发 vLLM 部署；定位并根治 `Gemma4ForCausalLM` 运行时 LoRA 键名静默失效隐患，建立 **全 FP32 Logits 精度门禁（误差 `< 1e-4`）** 与 **上线前同进程 `base vs adapter` 数值差分探针**。
- **60 轮受控 Harness 消融**：实证复杂原生 Skill（`+881 Token`、工具 `6 → 10`）在受限预算下 0 次触发且反降分；降维为仅增 **`+98 Token`** 的直接起草编辑 + 保留真实退出码短测试回执（`pytest-direct-patch`），在 4090 上将两轮严格/功能表现从基线 `16–19 / 19–21` 稳定提升至 **`20, 19 / 22, 22`**（两轮共同严格通过 17 题）。

---

## 系统架构

```mermaid
flowchart TD
    A["SWE-rebench 仓库级隔离集<br/>(37 仓库 / 50 题 + 零重叠门禁)"] --> B["8 路并发隔离沙箱 Rollout<br/>(vLLM + 480s / 28 工具 / 32K 上限)"]
    B --> C["失败采集与 OEC 数据飞轮<br/>(教师接管纠错 + Token Loss Mask)"]
    C --> D["单卡两阶段渐进 LoRA<br/>(冻结 Stage1 r16 + 增量 r4 = r20)"]
    C --> E["RL 与拒绝采样横向消融<br/>(Sampling-SFT-100 & AReaL 离线树形 GRPO)"]
    D --> F["LoRA 数学与推理生效门禁<br/>(FP32 Logits < 1e-4 / BF16 重载 / 同进程探针)"]
    E --> F
    F --> G["单卡 RTX 4090 60 轮 Harness 消融<br/>(51 套配置 + 同前缀同种子因果探针)"]
    G --> H["独立双口径评分与归档<br/>(严格 / 功能双口径 + SHA-256 核验)"]
```

---

## 核心受控实验结果

### 1. 多阶段后训练横向消融（单卡 A800-80GB，`SWE-rebench Lite50 v2`，8 并发，480s 强预算）

![SWE-rebench Lite50 v2 多阶段后训练消融](docs/assets/post_training_ablations.svg)

| 模型版本 | 训练范式与数据规模 | LoRA 秩 | 严格通过 (Pass@1) | 功能通过 | 明确提交 | 超时数 |
|---|---|---:|---:|---:|---:|---:|
| 无 LoRA 基线 | `gemma-4-31b-it-qat-w4a16-ct` | — | 18/50 (36%) | 19/50 (38%) | 37 | 14 |
| Stage1 OEC Mix V3 Clean | OEC 混合 + Token Loss Mask 清洗（312 题 / 133K Token） | r16 | 18/50 (36%) | 20/50 (40%) | — | 12 |
| **Stage2 V4（最优）** | **冻结 V3 r16 + 增量 r4（406 题 / 78.2K Token，32 updates）** | **r20** | **24/50 (48%)** | **25/50 (50%)** | **43** | **9** |
| Sampling-SFT-100 | 冻结 V4 r20 + 增量 r4（100 episodes / 25.7K Token） | r24 | 20/50 (40%) | 21/50 (42%) | 42 | 13 |
| Offline Tree-GRPO | AReaL 树形适配，冻结 V4 r20 + r4（246 组 / 984 轨迹 / 4.62M Token） | r24 | 20/50 (40%) | 21/50 (42%) | 41 | 11 |

> *版本命名说明*：`V1`–`V2` 为早期探索与外部轨迹毒化审计基线（详见 [`docs/technical-retrospective.md`](docs/technical-retrospective.md)）；`Stage1 V3 Clean`（`r16`）与 `Stage2 V4`（`r20`）为冻结后的两阶段渐进 LoRA 主线。补充大型仓库外推清单见 [`eval/verified10_manifest.json`](eval/verified10_manifest.json)。

### 2. 跨硬件延迟鸿沟与 Model–Harness 协同消融（单卡 RTX 4090 48GB，固定 V4 r20，60 轮 / 51 套配置）

将与 A800 完全一致的 9 工具 V4 r20 配置迁移至单卡消费级 RTX 4090（48GB）做 8 路 32K 并发时，受显存带宽限制，桶加权单 Token 端到端耗时增加 **+23.9%**（`0.0643 → 0.0797 s/tok`，KV 峰值 `82.8%`），导致 480s 超时翻倍（`9 → 19`），严格解决率从 A800 的 `24/50` 跌至 **`14/50`**（丢失的 12 题中 9 题超时、4 题已功能修对但未及提交）。通过砍掉 3 个冗余代码图工具（`9 → 6`）与 60 轮受控消融，成功在 4090 上将严格/功能拉回 **`20, 19 / 22, 22`**：

| Harness 方案（RTX 4090 48GB） | 首请求开销增量 | 严格通过 (50 题) | 功能通过 (50 题) | 超时数 | 复跑稳定性 / 说明 |
|---|---:|---:|---:|---:|---|
| 原始 9 工具配置（同 A800 24/50） | — | 14 | 18 | 19 | 单 Token 耗时比 A800 慢 23.9% |
| 原六工具基线（三轮） | +0 Token | 16 / 17 / 19 | 19 / 21 / 20 | 17 / 17 / 16 | 三轮共同严格 12 题 |
| 原生 `pytest-receipt` Skill（10 工具） | +881 Token | 17 | 20 | 14 | 50 题脚本调用 **0 次** |
| 轻量回执版（两轮） | +98 Token | 19 / 18 | 21 / 20 | 11 / 20 | 两轮共同严格 16 题 |
| **`pytest-direct-patch`（两轮）** | **+98 Token** | **20 / 19** | **22 / 22** | **14 / 16** | **两轮共同严格 17 题** |

### 3. 单卡消费级显卡推理性能与显存实测（RTX 4090 48GB：并发 vs 动态 LoRA 延迟税）

![单卡 RTX 4090 48GB 推理性能与并发实测](docs/assets/rtx4090_serving_profile.svg)

基于单卡 RTX 4090（48GB）冷 Prefill 流式生成 256 tokens 实测（纯文本 `Gemma4ForCausalLM` 4-bit 权重仅占 **`18.54 GiB`**，动态 `r20` LoRA 占 **`19.04 GiB`**；单路满血 32K BF16 KV Cache 约占 **`9.53 GiB`**）：

| 服务模式 | 上下文 | 并发 | 平均 TTFT | 单路 Decode | 系统总吞吐 | KV 峰值 |
|---|---:|---:|---:|---:|---:|---:|
| 动态 LoRA (`V4 r20`) | 2K / 16K / 30.5K | **1** | 0.92s / 9.25s / 20.19s | **34.3 / 32.2 / 30.3 tok/s** | 30.2 / 14.8 / 8.9 tok/s | 4.4% / 37.4% / 40.3% |
| 动态 LoRA (`V4 r20`) | 16K | **4 / 8** | 27.82s / 49.19s | 18.0 / **10.3 tok/s** | 22.0 / 21.4 tok/s | 65.2% / **95.8%** |
| **无 LoRA (`safe_merge` 等价)** | **2K / 16K / 30.5K** | **1** | **0.87s / 8.70s / 19.24s** | **42.6 / 38.5 / 36.5 tok/s** | 36.7 / 16.6 / 9.7 tok/s | 4.6% / 39.0% / 41.9% |

- **私有化单卡部署精确账本**：合并后纯文本 4-bit 权重 `18.54 GiB` + 1 路满血 32K KV `9.53 GiB` + 激活约 `~29.6 GiB`，**单卡 RTX 5090（32GB）即可原生满血流畅跑 32K（36.5–42.6 tok/s）**；RTX 4090（24GB）原生 BF16 KV 约支持 12K（开 FP8 KV 可扩至 ~24K）。实测动态 LoRA 在单并发下造成 **16.3%–19.3% 解码吞吐损失**（`safe_merge` 合并可提速 **+19.4%–23.9%**）；8 并发 16K 下 KV 直接顶满 **95.8%–99.7%** 引发队列阻塞（TTFT 暴涨 5.3×），完整解释了离线批量评测中的跨卡超时差异。详见 [`results/rtx4090_serving_benchmark.json`](results/rtx4090_serving_benchmark.json)。

---

## 仓库结构与工程模块

核心训练规划、OEC 路由、Tree-GRPO、safetensors 键名镜像与防泄露评测门禁均以**纯 Python 3.10+ 标准库内核**重构至 `src/gemma4_swe_agent/`，无需下载 31B 权重或 GPU 即可在本地离线完成单元测试与门禁校验：

```text
gemma4-swe-agent/
├── pyproject.toml                             # 标准 Python 包配置与 `gemma4-swe` 统一 CLI
├── .github/workflows/ci.yml                   # Python 3.10–3.12 Ruff + pytest + 样例命令 + 合规巡检 CI
├── src/gemma4_swe_agent/
│   ├── cli.py                                 # 统一 CLI（check-isolation / reduce-eval / audit-compaction / export-vllm-kv / add-runtime-aliases / probe-vllm / bench-serving / plan-sft）
│   ├── training/                              # 统一分母 Token-CE 打包、精确前缀合并、空思考/噪声 Loss Mask 清洗、LR 调度、分块滑窗掩码、渐进 LoRA 拼接与 Meta-Shell 导出
│   ├── serving/                               # 零依赖 safetensors 读写、Gemma-4 K->V 导出、4090 Alias 修复、在线数值探针、离线 FP32 精度门禁、并发流式压测
│   ├── oec/                                   # OEC 教师接管路由、只读检索误报过滤、重复循环门禁、学生对齐预算控制
│   ├── rl/                                    # 前缀共享 TokenTree、滑窗树注意力掩码、组优势、思考预算强停掩码与 GRPO 截断目标
│   └── evaluation/                            # 仓库/题号/项目名/补丁 SHA 四重防泄露门禁、严格/功能双口径聚合、上下文压缩观测黑洞审计
├── configs/                                   # 冻结 Agent 配置（pytest-direct-patch）、评测/LoRA 协议与单卡 4090 vLLM 启动模板
├── eval/                                      # 独立 CLI 包装器与 SHA-256 锁定的 Lite50 v2 / Verified10 评测清单
├── examples/                                  # 开箱即跑的最小 JSON/JSONL 示例数据
├── results/                                   # A800 后训练消融、RTX 4090 Harness 消融与单卡并发实测 JSON
├── scripts/                                   # 安全与路径巡检脚本（audit_repo_hygiene.py）与 SVG 图表生成脚本（render_charts.py）
├── tests/                                     # 离线零 GPU 单元测试套件（兼容 unittest 与 pytest）
└── docs/
    ├── assets/                                # 由 results/*.json 自动生成的 SVG 对比图
    ├── architecture.md                        # 模块架构与 10 道工程验证门禁说明
    └── technical-retrospective.md             # 深度排障复盘与负结果审计
```

---

## 快速安装与开箱即跑示例

```bash
# 可编辑安装（按需附加可选依赖：.[train]、.[serve]、.[dev]）
pip install -e .

# 运行全部离线单元测试（无需 GPU）
python3 -m unittest discover -s tests -v

# 运行仓库安全与路径巡检
python3 scripts/audit_repo_hygiene.py

# 使用内置 examples/ 样例开箱运行 4 条核心离线 CLI：
gemma4-swe check-isolation examples/sample_manifest.jsonl
gemma4-swe plan-sft examples/sample_train_records.jsonl --coalesce --mode balanced --updates 2
gemma4-swe reduce-eval examples/sample_eval_results.json --manifest examples/sample_cohort.json
gemma4-swe audit-compaction examples/sample_requests.json --sdk-reported 0

# GPU 推理部署与在线数值校验流程：
gemma4-swe export-vllm-kv --source ./adapter-r20 --output ./adapter-vllm --model-config ./config.json
gemma4-swe add-runtime-aliases --source ./adapter-vllm --output ./adapter-aliased
MODEL_DIR=/path/to/gemma-4-31b-it-qat-w4a16-ct ADAPTER_DIR=./adapter-aliased bash configs/serving/vllm-rtx4090.sh
gemma4-swe probe-vllm --base-url http://127.0.0.1:8000 --base-model base-qat --adapter-model stage2_v4_r20
gemma4-swe bench-serving --base-url http://127.0.0.1:8000 --model stage2_v4_r20 --prompt-tokens 16384 --concurrency 1
```

---

## 权重、数据与许可边界

- **代码与配置**：基于 [MIT License](LICENSE) 开源。
- **模型权重**：本仓库公开完整的后训练、数值校验、推理门禁与防泄露评测工程代码及冻结实验数据，不包含基座或 LoRA 二进制权重；基座模型（`gemma-4-31b-it-qat-w4a16-ct`）须遵循 Gemma 使用条款。
- **评测清单**：[`eval/`](eval/) 仅锁定公开基准的版本与元数据指纹（`nebius/SWE-rebench-leaderboard` 遵循 `CC-BY-4.0`，以及 `SWE-bench/SWE-bench_Verified`）。

详细模块设计见 [`docs/architecture.md`](docs/architecture.md)，工程排障复盘（1.51% 空思考边界误监督定位、外部轨迹四大毒化审计、4090 LoRA 静默失效、上下文压缩黑洞与 GRPO 负结果归因）见 [`docs/technical-retrospective.md`](docs/technical-retrospective.md)。
