"""Concurrent streaming serving benchmark and LoRA decode-tax calculator for OpenAI-compatible vLLM endpoints."""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def compute_serving_summary(
    samples: Sequence[dict[str, Any]],
    *,
    wall_seconds: float,
    model: str,
    prompt_tokens: int,
    concurrency: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Aggregate streaming request latencies into TTFT, per-stream decode TPS, and system output TPS."""
    if not samples or wall_seconds <= 0:
        raise ValueError("samples must be non-empty and wall_seconds must be positive")
    ttfts = [float(s["ttft_s"]) for s in samples]
    decode_rates: list[float] = []
    total_output_tokens = 0
    for sample in samples:
        out_tokens = int(sample["output_tokens"])
        total_output_tokens += out_tokens
        decode_window = max(float(sample["total_s"]) - float(sample["ttft_s"]), 1e-6)
        decode_tokens = max(out_tokens - 1, 1)
        decode_rates.append(decode_tokens / decode_window)

    return {
        "model": model,
        "prompt_tokens": prompt_tokens,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "completed_requests": len(samples),
        "ttft_mean_s": round(statistics.mean(ttfts), 4),
        "ttft_max_s": round(max(ttfts), 4),
        "per_stream_decode_tps": round(statistics.mean(decode_rates), 2),
        "system_output_tps": round(total_output_tokens / wall_seconds, 2),
        "total_output_tokens": total_output_tokens,
        "wall_seconds": round(wall_seconds, 4),
    }


def compute_lora_decode_tax(base_decode_tps: float, lora_decode_tps: float) -> dict[str, float]:
    """Compute single-stream dynamic LoRA latency tax (%) and expected merge speedup (%)."""
    if base_decode_tps <= 0 or lora_decode_tps <= 0:
        raise ValueError("Decode throughput values must be strictly positive")
    tax_pct = (1.0 - lora_decode_tps / base_decode_tps) * 100.0
    merge_speedup_pct = (base_decode_tps / lora_decode_tps - 1.0) * 100.0
    return {
        "base_decode_tps": round(base_decode_tps, 2),
        "lora_decode_tps": round(lora_decode_tps, 2),
        "lora_decode_tax_pct": round(tax_pct, 2),
        "safe_merge_speedup_pct": round(merge_speedup_pct, 2),
    }


def _stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    started = time.monotonic()
    first_token_at: float | None = None
    chunks = 0
    usage_tokens: int | None = None

    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            doc = json.loads(body)
            if doc.get("usage") and doc["usage"].get("completion_tokens") is not None:
                usage_tokens = int(doc["usage"]["completion_tokens"])
            choices = doc.get("choices") or []
            if choices and choices[0].get("text"):
                if first_token_at is None:
                    first_token_at = time.monotonic()
                chunks += 1

    finished = time.monotonic()
    total_s = finished - started
    ttft_s = (first_token_at - started) if first_token_at is not None else total_s
    return {
        "ttft_s": ttft_s,
        "total_s": total_s,
        "output_tokens": usage_tokens if usage_tokens is not None else chunks,
    }


def run_concurrency_benchmark(
    *,
    base_url: str,
    model: str,
    prompt_tokens: int,
    concurrency: int = 1,
    max_tokens: int = 256,
    timeout: float = 300.0,
    stream_fn: Callable[[str, str, str, int, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dispatch `concurrency` distinct cold-prefill streaming requests and report throughput metrics."""
    if concurrency < 1 or prompt_tokens < 16:
        raise ValueError("concurrency must be >= 1 and prompt_tokens >= 16")
    runner = stream_fn or _stream_completion
    # Unique per-stream salt disables prefix cache hits to measure true cold-prefill latency.
    prompts = [f"stream_{idx} " + ("code " * max(1, prompt_tokens - 4)) for idx in range(concurrency)]

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(runner, base_url, model, prompt, max_tokens, timeout) for prompt in prompts]
        samples = [fut.result() for fut in futures]
    wall_s = time.monotonic() - started

    return compute_serving_summary(
        samples,
        wall_seconds=wall_s,
        model=model,
        prompt_tokens=prompt_tokens,
        concurrency=concurrency,
        max_tokens=max_tokens,
    )
