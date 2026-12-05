"""Generate crisp, dependency-free SVG benchmark charts from `results/*.json`."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def render_post_training_svg(data: dict) -> str:
    runs = data["runs"]
    labels = [
        ("Base Baseline", "No LoRA"),
        ("Stage1 V3 Clean", "OEC r16"),
        ("Stage2 V4 (Best)", "Frozen r16+r4=r20"),
        ("Sampling-SFT-100", "r20+r4=r24"),
        ("Offline Tree-GRPO", "AReaL r24"),
    ]
    width, height = 820, 380
    left, right, top, bottom = 70, 30, 68, 76
    chart_w = width - left - right
    chart_h = height - top - bottom
    max_pct = 60.0

    def y_of(pct: float) -> float:
        return top + chart_h * (1.0 - pct / max_pct)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Post-Training Ablation Results on SWE-rebench Lite50 v2">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .title { font: 700 16px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .subtitle { font: 400 12px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #475569; }",
        "  .axis { stroke: #cbd5e1; stroke-width: 1; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }",
        "  .tick { font: 500 11px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #64748b; }",
        "  .label { font: 600 11.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #1e293b; }",
        "  .sublabel { font: 400 10.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #64748b; }",
        "  .val { font: 700 11px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .ref { stroke: #f59e0b; stroke-width: 1.5; stroke-dasharray: 6 4; }",
        "  .reftxt { font: 600 11px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #b45309; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="10" />',
        '<text class="title" x="28" y="30">Post-Training Ablations on SWE-rebench Lite50 v2 (Pass@1, A800-80GB)</text>',
        '<text class="subtitle" x="28" y="48">8-way concurrency · 480s wall-clock / 28-tool / 32K context cap · 50 tasks / 37 isolated repos</text>',
        # Legend
        '<rect x="530" y="20" width="12" height="12" rx="2" fill="#2563eb" />',
        '<text class="tick" x="547" y="30">Strict Resolve %</text>',
        '<rect x="655" y="20" width="12" height="12" rx="2" fill="#93c5fd" />',
        '<text class="tick" x="672" y="30">Functional Resolve %</text>',
    ]

    for pct in (0, 10, 20, 30, 40, 50, 60):
        y = y_of(pct)
        cls = "axis" if pct == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" />')
        parts.append(f'<text class="tick" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{pct}%</text>')

    # Full-precision reference line (~41.6%)
    ref_y = y_of(41.6)
    parts.append(f'<line class="ref" x1="{left}" y1="{ref_y:.1f}" x2="{width - right}" y2="{ref_y:.1f}" />')
    parts.append(f'<text class="reftxt" x="{width - right - 4}" y="{ref_y - 6:.1f}" text-anchor="end">Full-Precision Ref (~41.6%)</text>')

    group_w = chart_w / len(runs)
    bar_w = 34
    gap = 8

    for idx, (run, (main_lbl, sub_lbl)) in enumerate(zip(runs, labels)):
        cx = left + group_w * (idx + 0.5)
        strict_pct = run["strict_resolved"] * 2.0
        func_pct = run["functional_resolved"] * 2.0
        is_best = run["name"] == "stage2_v4_progressive_lora"
        strict_fill = "#1d4ed8" if is_best else "#2563eb"
        func_fill = "#60a5fa" if is_best else "#93c5fd"

        x1 = cx - bar_w - gap / 2
        y1 = y_of(strict_pct)
        h1 = y_of(0) - y1
        parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w}" height="{h1:.1f}" rx="4" fill="{strict_fill}" />')
        parts.append(f'<text class="val" x="{x1 + bar_w / 2:.1f}" y="{y1 - 6:.1f}" text-anchor="middle">{strict_pct:.0f}%</text>')

        x2 = cx + gap / 2
        y2 = y_of(func_pct)
        h2 = y_of(0) - y2
        parts.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w}" height="{h2:.1f}" rx="4" fill="{func_fill}" />')
        parts.append(f'<text class="val" x="{x2 + bar_w / 2:.1f}" y="{y2 - 6:.1f}" text-anchor="middle">{func_pct:.0f}%</text>')

        parts.append(f'<text class="label" x="{cx:.1f}" y="{height - 46}" text-anchor="middle">{main_lbl}</text>')
        parts.append(f'<text class="sublabel" x="{cx:.1f}" y="{height - 30}" text-anchor="middle">{sub_lbl} · {run["timeouts"]} timeouts</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def render_serving_svg(data: dict) -> str:
    # Compare single-stream decode TPS across 2K / 16K / 30.5K (No-LoRA merged vs Dynamic LoRA)
    # plus right-hand panel showing 16K concurrency scaling (c=1, 4, 8)
    lora_rows = {(r["model"], r["prompt_tokens"], r["concurrency"]): r for r in data["with_dynamic_lora"]}
    merged_rows = {(r["prompt_tokens"], r["concurrency"]): r for r in data["without_lora_safe_merge_equivalent"]}

    width, height = 840, 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Single RTX 4090 48GB Serving Profile">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .title { font: 700 15.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .subtitle { font: 400 11.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #475569; }",
        "  .panel { font: 700 12.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #1e293b; }",
        "  .axis { stroke: #cbd5e1; stroke-width: 1; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }",
        "  .tick { font: 500 10.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #64748b; }",
        "  .val { font: 700 10.5px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .kv { font: 600 10px -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; fill: #dc2626; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="10" />',
        '<text class="title" x="26" y="28">Single Consumer RTX 4090 (48GB) Serving Profile — Gemma-4-31B W4A16</text>',
        '<text class="subtitle" x="26" y="45">Cold-prefill streaming 256 tokens · Text-only weights 18.54 GiB (merged) / 19.04 GiB (dynamic r20 LoRA)</text>',
    ]

    # Left panel: Single-stream LoRA latency tax
    l_left, l_top, l_w, l_h = 64, 92, 330, 200
    parts.append(f'<text class="panel" x="{l_left}" y="76">A. Single-Stream Decode (LoRA Tax: 16.3%–19.3%)</text>')
    parts.append('<rect x="210" y="330" width="11" height="11" rx="2" fill="#0d9488" />')
    parts.append('<text class="tick" x="226" y="339">Merged (No LoRA)</text>')
    parts.append('<rect x="335" y="330" width="11" height="11" rx="2" fill="#6366f1" />')
    parts.append('<text class="tick" x="351" y="339">Dynamic r20 LoRA</text>')

    max_tps = 50.0
    for tps in (0, 10, 20, 30, 40, 50):
        y = l_top + l_h * (1.0 - tps / max_tps)
        cls = "axis" if tps == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{l_left}" y1="{y:.1f}" x2="{l_left + l_w}" y2="{y:.1f}" />')
        parts.append(f'<text class="tick" x="{l_left - 8}" y="{y + 3.5:.1f}" text-anchor="end">{tps}</text>')

    contexts = [(2048, "2K"), (16384, "16K"), (30500, "30.5K")]
    step_w = l_w / len(contexts)
    bw = 30
    for idx, (ctx, lbl) in enumerate(contexts):
        cx = l_left + step_w * (idx + 0.5)
        m_tps = merged_rows[(ctx, 1)]["per_stream_decode_tps"]
        d_tps = lora_rows[("stage2_v4_r20", ctx, 1)]["per_stream_decode_tps"]

        y_m = l_top + l_h * (1.0 - m_tps / max_tps)
        parts.append(f'<rect x="{cx - bw - 3:.1f}" y="{y_m:.1f}" width="{bw}" height="{l_top + l_h - y_m:.1f}" rx="3" fill="#0d9488" />')
        parts.append(f'<text class="val" x="{cx - bw / 2 - 3:.1f}" y="{y_m - 5:.1f}" text-anchor="middle">{m_tps:.1f}</text>')

        y_d = l_top + l_h * (1.0 - d_tps / max_tps)
        parts.append(f'<rect x="{cx + 3:.1f}" y="{y_d:.1f}" width="{bw}" height="{l_top + l_h - y_d:.1f}" rx="3" fill="#6366f1" />')
        parts.append(f'<text class="val" x="{cx + bw / 2 + 3:.1f}" y="{y_d - 5:.1f}" text-anchor="middle">{d_tps:.1f}</text>')

        parts.append(f'<text class="tick" x="{cx:.1f}" y="{l_top + l_h + 18}" text-anchor="middle">{lbl} ctx</text>')

    # Right panel: 16K concurrency vs KV saturation (Dynamic LoRA)
    r_left, r_top, r_w, r_h = 478, 92, 330, 200
    parts.append(f'<text class="panel" x="{r_left}" y="76">B. 16K Context Batch Scaling (KV Saturation Cliff)</text>')
    parts.append('<rect x="520" y="330" width="11" height="11" rx="2" fill="#2563eb" />')
    parts.append('<text class="tick" x="536" y="339">Decode tok/s / stream</text>')
    parts.append('<rect x="668" y="330" width="11" height="11" rx="2" fill="#f97316" />')
    parts.append('<text class="tick" x="684" y="339">Mean TTFT (s)</text>')

    max_val = 60.0
    for val in (0, 15, 30, 45, 60):
        y = r_top + r_h * (1.0 - val / max_val)
        cls = "axis" if val == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{r_left}" y1="{y:.1f}" x2="{r_left + r_w}" y2="{y:.1f}" />')
        parts.append(f'<text class="tick" x="{r_left - 8}" y="{y + 3.5:.1f}" text-anchor="end">{val}</text>')

    concs = [1, 4, 8]
    c_step = r_w / len(concs)
    for idx, conc in enumerate(concs):
        cx = r_left + c_step * (idx + 0.5)
        row = lora_rows[("stage2_v4_r20", 16384, conc)]
        tps = row["per_stream_decode_tps"]
        ttft = row["ttft_mean_s"]
        kv = row["peak_kv_usage_pct"]

        y_t = r_top + r_h * (1.0 - tps / max_val)
        parts.append(f'<rect x="{cx - bw - 3:.1f}" y="{y_t:.1f}" width="{bw}" height="{r_top + r_h - y_t:.1f}" rx="3" fill="#2563eb" />')
        parts.append(f'<text class="val" x="{cx - bw / 2 - 3:.1f}" y="{y_t - 5:.1f}" text-anchor="middle">{tps:.1f}</text>')

        y_f = r_top + r_h * (1.0 - ttft / max_val)
        parts.append(f'<rect x="{cx + 3:.1f}" y="{y_f:.1f}" width="{bw}" height="{r_top + r_h - y_f:.1f}" rx="3" fill="#f97316" />')
        parts.append(f'<text class="val" x="{cx + bw / 2 + 3:.1f}" y="{y_f - 5:.1f}" text-anchor="middle">{ttft:.1f}s</text>')

        parts.append(f'<text class="tick" x="{cx:.1f}" y="{r_top + r_h + 16}" text-anchor="middle">c={conc}</text>')
        parts.append(f'<text class="kv" x="{cx:.1f}" y="{r_top + r_h + 30}" text-anchor="middle">KV {kv:.1f}%</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    post_data = json.loads((RESULTS_DIR / "post_training_ablations.json").read_text(encoding="utf-8"))
    serving_data = json.loads((RESULTS_DIR / "rtx4090_serving_benchmark.json").read_text(encoding="utf-8"))

    (ASSETS_DIR / "post_training_ablations.svg").write_text(render_post_training_svg(post_data), encoding="utf-8")
    (ASSETS_DIR / "rtx4090_serving_profile.svg").write_text(render_serving_svg(serving_data), encoding="utf-8")
    print("Generated SVG charts under", ASSETS_DIR)


if __name__ == "__main__":
    main()
