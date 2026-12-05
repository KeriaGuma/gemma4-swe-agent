"""In-process vLLM numerical serving gate (interleaved base / adapter / base top-logprobs probe).

Before running any benchmark or rollout, this gate verifies that the served LoRA
adapter produces a statistically unambiguous logits shift (`adapter_effect >
max(min_effect, noise_multiplier * base_repeat_noise)`) relative to the same
process's base-model non-determinism, catching silent LoRA fallback immediately.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

DEFAULT_PROBE_PROMPTS: tuple[str, ...] = (
    "Find and fix an off-by-one error in this Python function: def count(xs): return len(xs)-1",
    "You are repairing a repository issue. Inspect the source file and produce a minimal safe patch.",
)


def evaluate_probe_logprobs(
    first_base: Mapping[str, float],
    repeat_base: Mapping[str, float],
    adapted: Mapping[str, float],
    after_base: Mapping[str, float],
    *,
    min_effect: float = 1e-5,
    noise_multiplier: float = 5.0,
) -> dict[str, Any]:
    """Compare interleaved `(base, base, adapter, base)` top-logprobs dictionaries."""
    common_base = set(first_base) & set(repeat_base) & set(after_base)
    if not common_base:
        raise ValueError("No overlapping top-logprob tokens across repeated base calls")
    base_repeat_noise = max(
        abs(float(first_base[tok]) - float(other[tok]))
        for other in (repeat_base, after_base)
        for tok in common_base
    )
    shared_adapted = set(first_base) & set(adapted)
    adapter_effect = (
        max(abs(float(first_base[tok]) - float(adapted[tok])) for tok in shared_adapted)
        if shared_adapted
        else None
    )
    top_k_disjoint = not shared_adapted
    threshold = max(min_effect, noise_multiplier * base_repeat_noise)
    effect_exceeds_noise = top_k_disjoint or (adapter_effect is not None and adapter_effect > threshold)
    return {
        "base_repeat_noise": base_repeat_noise,
        "adapter_effect": adapter_effect,
        "threshold": threshold,
        "top_k_disjoint": top_k_disjoint,
        "effect_exceeds_noise": effect_exceeds_noise,
        "passed": effect_exceeds_noise,
    }


def _default_http_json(base_url: str, route: str, body: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/" + route.lstrip("/")
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def run_live_numerical_gate(
    *,
    base_url: str,
    base_model: str,
    adapter_model: str,
    prompts: Sequence[str] = DEFAULT_PROBE_PROMPTS,
    logprobs: int = 20,
    seed: int = 42,
    timeout: float = 60.0,
    require_all: bool = True,
    request_fn: Callable[[str, str, dict[str, Any] | None, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Query a live OpenAI-compatible vLLM server and assert LoRA numerical activation."""
    call_api = request_fn or _default_http_json
    started = time.monotonic()

    models_doc = call_api(base_url, "/v1/models", None, timeout)
    served = [entry["id"] for entry in models_doc.get("data", [])]
    if base_model not in served:
        raise RuntimeError(f"Base model {base_model!r} not in served models: {served}")
    if adapter_model not in served:
        raise RuntimeError(f"Adapter model {adapter_model!r} not in served models: {served}")

    probes: list[dict[str, Any]] = []
    for index, text in enumerate(prompts):
        render = call_api(
            base_url,
            "/v1/chat/completions/render",
            {
                "model": base_model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 64,
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout,
        )
        token_ids = render["token_ids"]
        snapshots: list[dict[str, float]] = []
        for model_name in (base_model, base_model, adapter_model, base_model):
            doc = call_api(
                base_url,
                "/v1/completions",
                {
                    "model": model_name,
                    "prompt": token_ids,
                    "max_tokens": 1,
                    "temperature": 0,
                    "seed": seed,
                    "logprobs": logprobs,
                },
                timeout,
            )
            if doc.get("model") != model_name:
                raise AssertionError(f"Server routed to unexpected model: {doc.get('model')} != {model_name}")
            snapshots.append(doc["choices"][0]["logprobs"]["top_logprobs"][0])

        metrics = evaluate_probe_logprobs(*snapshots)
        metrics.update({"probe_index": index, "prompt_tokens": len(token_ids)})
        probes.append(metrics)

    passed = all(p["passed"] for p in probes) if require_all else any(p["passed"] for p in probes)
    return {
        "passed": passed,
        "base_model": base_model,
        "adapter_model": adapter_model,
        "served_models": served,
        "probes": probes,
        "elapsed_seconds": time.monotonic() - started,
    }
