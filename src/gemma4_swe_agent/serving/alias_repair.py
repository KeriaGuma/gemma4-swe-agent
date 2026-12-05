"""Add runtime alias keys to PEFT safetensors to prevent silent LoRA fallback on heterogeneous vLLM builds.

Some `Gemma4ForCausalLM` serving builds look up decoder LoRA modules under
`.self_decoder.decoder_layers.` rather than `.language_model.layers.` and
silently skip unmatched keys without raising an error. Mirroring each source
tensor under its runtime alias preserves backward compatibility while guaranteeing
activation across both runtimes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from gemma4_swe_agent.serving.safetensors_io import read_safetensors, sha256_file, write_safetensors

DEFAULT_SOURCE_SEGMENT = ".language_model.layers."
DEFAULT_ALIAS_SEGMENT = ".self_decoder.decoder_layers."


def add_runtime_aliases(
    source_adapter_dir: Path,
    output_dir: Path,
    *,
    source_segment: str = DEFAULT_SOURCE_SEGMENT,
    alias_segment: str = DEFAULT_ALIAS_SEGMENT,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Create a runtime-aliased copy of a LoRA adapter with exact byte-level verification."""
    source_adapter_dir = Path(source_adapter_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    source_weights = source_adapter_dir / "adapter_model.safetensors"
    actual_source_sha = sha256_file(source_weights)
    if expected_source_sha256 is not None and actual_source_sha != expected_source_sha256:
        raise ValueError(
            f"Source adapter SHA mismatch: expected {expected_source_sha256}, got {actual_source_sha}"
        )

    original, metadata = read_safetensors(source_weights)
    if not original:
        raise ValueError(f"No tensors found in {source_weights}")

    combined = dict(original)
    alias_pairs: list[dict[str, str]] = []
    for name, record in original.items():
        if name.count(source_segment) != 1:
            continue
        alias_name = name.replace(source_segment, alias_segment, 1)
        if alias_name in combined:
            raise ValueError(f"Alias key already exists in source adapter: {alias_name}")
        combined[alias_name] = record
        alias_pairs.append({"source": name, "alias": alias_name})

    if not alias_pairs:
        raise ValueError(f"No tensor keys matched source segment {source_segment!r}")

    output_dir.mkdir(parents=True)
    for item in source_adapter_dir.iterdir():
        if item.is_file() and item.name != source_weights.name:
            shutil.copy2(item, output_dir / item.name)

    target_weights = output_dir / source_weights.name
    out_meta = dict(metadata)
    out_meta.setdefault("format", "pt")
    alias_sha = write_safetensors(target_weights, combined, metadata=out_meta)

    reloaded, _ = read_safetensors(target_weights)
    for pair in alias_pairs:
        if reloaded[pair["source"]] != reloaded[pair["alias"]]:
            raise AssertionError(f"Alias tensor byte mismatch: {pair}")

    proof = {
        "passed": True,
        "source_sha256": actual_source_sha,
        "alias_sha256": alias_sha,
        "source_segment": source_segment,
        "alias_segment": alias_segment,
        "original_tensors": len(original),
        "alias_tensors": len(alias_pairs),
        "output_tensors": len(combined),
        "all_original_and_alias_tensors_byte_equal": True,
    }
    (output_dir / "alias-verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    return proof
