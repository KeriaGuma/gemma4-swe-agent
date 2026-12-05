"""Serving compatibility, runtime alias repair, and numerical verification gates."""

from gemma4_swe_agent.serving.alias_repair import add_runtime_aliases
from gemma4_swe_agent.serving.benchmark import (
    compute_lora_decode_tax,
    compute_serving_summary,
    run_concurrency_benchmark,
)
from gemma4_swe_agent.serving.fp32_verification import compare_buffers, compare_logit_vectors
from gemma4_swe_agent.serving.numerical_probe import (
    DEFAULT_PROBE_PROMPTS,
    evaluate_probe_logprobs,
    run_live_numerical_gate,
)
from gemma4_swe_agent.serving.safetensors_io import (
    TensorRecord,
    read_safetensors,
    sha256_bytes,
    sha256_file,
    write_safetensors,
)
from gemma4_swe_agent.serving.vllm_export import export_vllm_kv_mirror

__all__ = [
    "DEFAULT_PROBE_PROMPTS",
    "TensorRecord",
    "add_runtime_aliases",
    "compare_buffers",
    "compare_logit_vectors",
    "compute_lora_decode_tax",
    "compute_serving_summary",
    "evaluate_probe_logprobs",
    "export_vllm_kv_mirror",
    "read_safetensors",
    "run_concurrency_benchmark",
    "run_live_numerical_gate",
    "sha256_bytes",
    "sha256_file",
    "write_safetensors",
]
