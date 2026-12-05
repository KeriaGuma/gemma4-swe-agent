"""Progressive LoRA utilities: frozen-parent integrity, exact rank-additive concatenation, and meta-shell export.

Given two LoRA adapters with identical scaling `alpha / r` (e.g. frozen parent
`r=16, alpha=32` and incremental branch `r=4, alpha=8`), concatenating `lora_A`
along dim 0 and `lora_B` along dim 1 yields an exact single rank-`r1+r2` adapter
(`r=20, alpha=40`) with zero lossy compression and zero base-weight modification:

    s * (B_1 A_1 + B_2 A_2) = s * [B_1, B_2] [A_1; A_2]
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Stream-hash a file with SHA-256."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_parent(model: Any, parent_path: Path, parent_adapter_name: str = "parent") -> dict[str, Any]:
    """Assert that every frozen parent LoRA tensor is unchanged and received zero gradients."""
    import torch
    from safetensors.torch import load_file

    weight_path = Path(parent_path) / "adapter_model.safetensors"
    expected = load_file(str(weight_path))
    marker = f".{parent_adapter_name}."
    actual = {
        name.replace(marker, "."): param
        for name, param in model.named_parameters()
        if ".lora_" in name and marker in name
    }
    if set(expected) != set(actual) or not actual:
        raise AssertionError(f"Parent adapter key mismatch: expected={len(expected)} actual={len(actual)}")
    for name, param in actual.items():
        if param.requires_grad or param.grad is not None:
            raise AssertionError(f"Frozen parent tensor received grad or requires_grad: {name}")
        if not torch.equal(expected[name], param.detach().cpu()):
            raise AssertionError(f"Frozen parent tensor mutated: {name}")
    return {
        "passed": True,
        "tensors": len(actual),
        "parent_file_sha256": file_sha256(weight_path),
        "all_values_exactly_unchanged": True,
        "parent_gradients_none": True,
    }


def concatenate_adapters(parent_dir: Path, delta_dir: Path, output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Exact rank-additive concatenation of two equal-scaling LoRA adapters with random-projection proof."""
    import torch
    from safetensors.torch import load_file, save_file

    parent_dir = Path(parent_dir)
    delta_dir = Path(delta_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    parent_cfg = json.loads((parent_dir / "adapter_config.json").read_text(encoding="utf-8"))
    delta_cfg = json.loads((delta_dir / "adapter_config.json").read_text(encoding="utf-8"))
    for cfg in (parent_cfg, delta_cfg):
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora") or cfg.get("use_dora"):
            raise ValueError("Rank-additive concatenation requires uniform non-DoRA/non-rsLoRA adapters")
    if parent_cfg["target_modules"] != delta_cfg["target_modules"]:
        raise ValueError("Parent and delta target_modules must match exactly")

    r_parent, alpha_parent = int(parent_cfg["r"]), float(parent_cfg["lora_alpha"])
    r_delta, alpha_delta = int(delta_cfg["r"]), float(delta_cfg["lora_alpha"])
    scale_parent = alpha_parent / r_parent
    scale_delta = alpha_delta / r_delta
    if abs(scale_parent - scale_delta) > 1e-12:
        raise ValueError(
            f"Scaling mismatch between parent ({scale_parent}) and delta ({scale_delta}); "
            "exact rank-additive concatenation requires equal alpha/r."
        )

    parent_weights = load_file(str(parent_dir / "adapter_model.safetensors"))
    delta_weights = load_file(str(delta_dir / "adapter_model.safetensors"))
    if set(parent_weights) != set(delta_weights) or not parent_weights:
        raise ValueError("Parent and delta adapter tensor keys do not match")

    combined: dict[str, Any] = {}
    for key in parent_weights:
        if ".lora_A." in key:
            dim = 0
        elif ".lora_B." in key:
            dim = 1
        else:
            raise ValueError(f"Unexpected non-LoRA tensor key: {key}")
        merged = torch.cat([parent_weights[key], delta_weights[key]], dim=dim).contiguous()
        if not torch.equal(merged.narrow(dim, 0, r_parent), parent_weights[key]):
            raise AssertionError(f"Parent block mismatch for {key}")
        if not torch.equal(merged.narrow(dim, r_parent, r_delta), delta_weights[key]):
            raise AssertionError(f"Delta block mismatch for {key}")
        combined[key] = merged

    output_rank = r_parent + r_delta
    output_alpha = int(round(scale_parent * output_rank))
    output_dir.mkdir(parents=True)
    out_cfg = deepcopy(delta_cfg)
    out_cfg.update(r=output_rank, lora_alpha=output_alpha, inference_mode=True)
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    out_weights_path = output_dir / "adapter_model.safetensors"
    save_file(combined, str(out_weights_path), metadata={"format": "pt"})

    restored = load_file(str(out_weights_path))
    if not all(torch.equal(val, restored[key]) for key, val in combined.items()):
        raise AssertionError("Reloaded concatenated adapter tensors differ from in-memory tensors")

    # Independent factorized random projection check without materializing dense weight deltas.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    worst_abs_error = 0.0
    for key in parent_weights:
        if ".lora_A." not in key:
            continue
        key_b = key.replace(".lora_A.", ".lora_B.")
        probe_x = torch.randn((2, parent_weights[key].shape[1]), generator=generator)
        ref = scale_parent * (
            (probe_x @ parent_weights[key].float().T) @ parent_weights[key_b].float().T
            + (probe_x @ delta_weights[key].float().T) @ delta_weights[key_b].float().T
        )
        got = scale_parent * ((probe_x @ restored[key].float().T) @ restored[key_b].float().T)
        err = float((got - ref).abs().max().item())
        worst_abs_error = max(worst_abs_error, err)
        if not torch.allclose(got, ref, rtol=2e-5, atol=2e-6):
            raise AssertionError(f"Factorized projection mismatch at {key}: max_abs={err}")

    proof = {
        "passed": True,
        "parent_rank": r_parent,
        "delta_rank": r_delta,
        "output_rank": output_rank,
        "output_alpha": output_alpha,
        "scaling": scale_parent,
        "source_tensors": len(parent_weights),
        "output_tensors": len(combined),
        "all_factor_blocks_exact": True,
        "random_projection_max_abs_error": worst_abs_error,
        "parent_sha256": file_sha256(parent_dir / "adapter_model.safetensors"),
        "delta_sha256": file_sha256(delta_dir / "adapter_model.safetensors"),
        "output_sha256": file_sha256(out_weights_path),
        "lossy_compression": False,
        "base_weight_merge": False,
    }
    (output_dir / "concatenation-audit.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    return proof


def save_clean_adapter_meta_shell(
    folder: Path,
    model_config: Any,
    lora_config: Any,
    state: dict[str, Any],
    expected_shapes: dict[str, list[int]],
) -> dict[str, Any]:
    """Serialize gathered LoRA tensors through an unwrapped meta-device PEFT shell.

    Avoids PEFT structural tuner prefix filtering on wrapped/checkpointed models
    without allocating 31B base weights.
    """
    import torch
    from peft import get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText

    folder = Path(folder)
    if set(state) != set(expected_shapes) or not state:
        raise ValueError("state_keys_mismatch_expected_schema")
    for key, tensor in state.items():
        if "lora_" not in key or ".default." not in key or list(tensor.shape) != expected_shapes[key]:
            raise ValueError(f"Invalid LoRA tensor key or shape: {key}")
        if tensor.ndim != 2 or tensor.numel() == 0 or not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite or invalid LoRA tensor: {key}")

    with torch.device("meta"):
        shell = AutoModelForImageTextToText.from_config(
            deepcopy(model_config), dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        shell = get_peft_model(shell, deepcopy(lora_config))

    schema = {name: list(param.shape) for name, param in shell.named_parameters() if param.requires_grad}
    if schema != expected_shapes:
        raise AssertionError(
            f"Meta-shell schema mismatch: missing={set(expected_shapes) - set(schema)} "
            f"extra={set(schema) - set(expected_shapes)}"
        )
    if not all(param.is_meta for param in shell.parameters()):
        raise AssertionError("Meta-shell serializer must not allocate base weights")

    shell.save_pretrained(folder, state_dict=state, safe_serialization=True, save_embedding_layers=False)
    config_path = folder / "adapter_config.json"
    cfg_payload = json.loads(config_path.read_text(encoding="utf-8"))
    before = cfg_payload.get("base_model_name_or_path")
    canonical_base = lora_config.base_model_name_or_path
    if canonical_base:
        cfg_payload["base_model_name_or_path"] = canonical_base
        config_path.write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")

    saved = load_file(str(folder / "adapter_model.safetensors"))
    canonical = {name.replace(".default.", "."): tensor for name, tensor in state.items()}
    if len(canonical) != len(state) or set(saved) != set(canonical):
        raise AssertionError(f"Saved tensor set mismatch: {len(saved)} vs {len(canonical)}")
    if not all(torch.equal(saved[name], tensor) for name, tensor in canonical.items()):
        raise AssertionError("Saved LoRA values differ from gathered tensors")

    report = {
        "passed": True,
        "trainable_tensors": len(state),
        "saved_tensors": len(saved),
        "base_identity_before": before,
        "base_identity_canonical": canonical_base,
        "shapes_match": True,
        "all_finite": True,
        "values_exactly_preserved": True,
        "base_weight_allocation": False,
    }
    (folder / "serialization-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
