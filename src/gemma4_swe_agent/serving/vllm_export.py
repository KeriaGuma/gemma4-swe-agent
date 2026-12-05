"""Export Gemma-4 tied full-attention `k_proj` LoRA adapters into vLLM's separate `v_proj` slots.

In HuggingFace Gemma-4 with `attention_k_eq_v=True`, full-attention layers reuse
the adapted K projection for V. Packed-QKV vLLM builds only duplicate base K at
checkpoint load and require explicit `v_proj` LoRA tensors to match HF behavior.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from gemma4_swe_agent.serving.safetensors_io import read_safetensors, sha256_file, write_safetensors


def export_vllm_kv_mirror(
    source_adapter_dir: Path,
    output_dir: Path,
    model_config_path: Path,
    *,
    expected_full_layers: int | None = None,
) -> dict[str, Any]:
    """Mirror full-attention `k_proj` LoRA A/B weights into `v_proj` slots for vLLM serving."""
    source_adapter_dir = Path(source_adapter_dir)
    output_dir = Path(output_dir)
    model_config_path = Path(model_config_path)

    if output_dir.exists():
        raise FileExistsError(f"Output adapter directory already exists: {output_dir}")

    model_cfg = json.loads(model_config_path.read_text(encoding="utf-8"))
    text_cfg = model_cfg.get("text_config", model_cfg)
    if not text_cfg.get("attention_k_eq_v"):
        raise ValueError("Model config does not set attention_k_eq_v=True; K->V mirroring not required")

    adapter_cfg = json.loads((source_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_cfg.get("rank_pattern") or adapter_cfg.get("alpha_pattern"):
        raise ValueError("Rank/alpha pattern overrides are not supported by packed-QKV mirroring")

    source_weights = source_adapter_dir / "adapter_model.safetensors"
    original, metadata = read_safetensors(source_weights)
    exported = dict(original)

    pairs: list[dict[str, str]] = []
    full_layers = [
        layer_idx for layer_idx, kind in enumerate(text_cfg["layer_types"]) if kind == "full_attention"
    ]
    if expected_full_layers is not None and len(full_layers) != expected_full_layers:
        raise ValueError(f"Expected {expected_full_layers} full_attention layers, found {len(full_layers)}")

    for layer_idx in full_layers:
        for suffix in ("lora_A.weight", "lora_B.weight"):
            needle = f"layers.{layer_idx}.self_attn.k_proj.{suffix}"
            matches = [name for name in original if name.endswith(needle)]
            if len(matches) != 1:
                raise ValueError(f"Expected unique k_proj LoRA tensor for layer {layer_idx} ({suffix}): {matches}")
            k_key = matches[0]
            v_key = k_key.replace(".k_proj.", ".v_proj.")
            if v_key in original:
                raise ValueError(f"v_proj LoRA tensor already exists in source adapter: {v_key}")
            exported[v_key] = original[k_key]
            pairs.append({"k": k_key, "v": v_key})

    output_dir.mkdir(parents=True)
    for item in source_adapter_dir.iterdir():
        if item.is_file() and item.name != source_weights.name:
            shutil.copy2(item, output_dir / item.name)

    target_weights = output_dir / source_weights.name
    out_meta = dict(metadata)
    out_meta.setdefault("format", "pt")
    exported_sha = write_safetensors(target_weights, exported, metadata=out_meta)

    reloaded, _ = read_safetensors(target_weights)
    for key, expected_rec in original.items():
        if reloaded[key] != expected_rec:
            raise AssertionError(f"Original tensor altered during export: {key}")
    for pair in pairs:
        if reloaded[pair["k"]] != reloaded[pair["v"]]:
            raise AssertionError(f"Mirrored K/V tensor mismatch: {pair}")

    manifest = {
        "source": str(source_adapter_dir),
        "output": str(output_dir),
        "source_sha256": sha256_file(source_weights),
        "exported_sha256": exported_sha,
        "source_tensor_count": len(original),
        "exported_tensor_count": len(exported),
        "mirrored_pair_count": len(pairs),
        "original_tensors_exactly_preserved": True,
        "mirrored_tensors_exactly_equal": True,
        "pairs": pairs,
        "reason": "Mirror tied full-attention K LoRA adapters into vLLM packed-QKV V slots.",
    }
    (output_dir / "vllm-export-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
