"""Offline FP32 logits equivalence, buffer inventory, and BF16 reload admission gate.

Implements the numerical checks specified in `configs/protocols/lora-verification-v1.json`:
- Full-FP32 (no autocast, no TF32) last-position full-vocabulary logits comparison
  (`stacked vs. concatenated` and `concatenated vs. safe_merge`, strict limit `< 1e-4`)
- Non-persistent buffer preservation (FP32 RoPE `inv_freq`) across BF16 casts
- Exact tensor-by-tensor serialization audit across tied aliases
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def compare_logit_vectors(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    probe_names: Sequence[str],
    *,
    strict_limit: float = 1e-4,
    general_limit: float = 1e-3,
) -> dict[str, Any]:
    """Compute per-probe max_abs, mean_abs, and top-1 agreement across full-vocabulary logits."""
    if not (len(left) == len(right) == len(probe_names)) or not probe_names:
        raise ValueError("Probe logits and names must be non-empty and have matching lengths")

    per_probe: list[dict[str, Any]] = []
    for vec_a, vec_b, name in zip(left, right, probe_names, strict=True):
        if len(vec_a) != len(vec_b) or len(vec_a) == 0:
            raise ValueError(f"Logit vector length mismatch for probe {name}")
        # Support both PyTorch tensors and plain Python sequences without importing torch.
        if hasattr(vec_a, "detach") and hasattr(vec_b, "detach"):
            diff = (vec_a.detach().float() - vec_b.detach().float()).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())
            left_top1 = int(vec_a.argmax().item())
            right_top1 = int(vec_b.argmax().item())
        else:
            diffs = [abs(float(x) - float(y)) for x, y in zip(vec_a, vec_b)]
            max_abs = max(diffs)
            mean_abs = sum(diffs) / len(diffs)
            left_top1 = max(range(len(vec_a)), key=lambda i: vec_a[i])
            right_top1 = max(range(len(vec_b)), key=lambda i: vec_b[i])
        per_probe.append(
            {
                "probe": name,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "left_top1": left_top1,
                "right_top1": right_top1,
                "top1_equal": left_top1 == right_top1,
            }
        )

    worst = max(row["max_abs_diff"] for row in per_probe)
    return {
        "per_probe": per_probe,
        "max_abs_diff": worst,
        "all_top1_equal": all(row["top1_equal"] for row in per_probe),
        "strict_1e4_passed": worst < strict_limit,
        "general_1e3_passed": worst < general_limit,
    }


def compare_buffers(
    before: Mapping[str, Mapping[str, Any]],
    reloaded: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare pre-save and reloaded runtime buffer inventories (numeric SHA vs. storage dtype)."""
    differences = {
        name: {"before": before.get(name), "reloaded": reloaded.get(name)}
        for name in sorted(set(before) | set(reloaded))
        if before.get(name) != reloaded.get(name)
    }
    values_equal = set(before) == set(reloaded) and all(
        before[name]["shape"] == reloaded[name]["shape"]
        and before[name]["numeric_sha256"] == reloaded[name]["numeric_sha256"]
        for name in before
    )
    return {
        "all_numeric_values_exact": values_equal,
        "dtype_or_storage_differences": differences,
        "diagnostic_only": True,
    }


def buffer_inventory(model: Any) -> dict[str, dict[str, Any]]:
    """Record dtype, shape, raw SHA-256, and FP32-normalized SHA-256 for every model buffer."""
    import torch

    out: dict[str, dict[str, Any]] = {}
    for name, buf in model.named_buffers():
        module_path, key = name.rsplit(".", 1) if "." in name else ("", name)
        module = model.get_submodule(module_path) if module_path else model
        value = buf.detach().cpu().contiguous()
        raw = value.reshape(-1).view(torch.uint8).numpy()
        numeric = (value.float() if value.is_floating_point() else value).reshape(-1).view(torch.uint8).numpy()
        out[name] = {
            "dtype": str(buf.dtype),
            "shape": list(buf.shape),
            "sha256": hashlib.sha256(memoryview(raw)).hexdigest(),
            "numeric_sha256": hashlib.sha256(memoryview(numeric)).hexdigest(),
            "persistent": key not in module._non_persistent_buffers_set,
        }
    return out


def cast_preserving_fp32_rope(model: Any, dtype: Any, device: Any) -> dict[str, Any]:
    """Cast model parameters to `dtype` on `device` while keeping non-persistent RoPE buffers in FP32."""
    import torch

    saved: dict[str, Any] = {}
    for name, buf in model.named_buffers():
        module_path, key = name.rsplit(".", 1) if "." in name else ("", name)
        module = model.get_submodule(module_path) if module_path else model
        if key in module._non_persistent_buffers_set:
            saved[name] = buf.detach().clone()
    model.to(dtype=dtype, device=device)
    for name, buf in saved.items():
        module_path, key = name.rsplit(".", 1)
        model.get_submodule(module_path)._buffers[key] = buf.to(device=device)
    for name, buf in model.named_buffers():
        if "rotary_emb" in name and "inv_freq" in name and buf.dtype != torch.float32:
            raise AssertionError(f"RoPE buffer lost FP32 precision: {name} ({buf.dtype})")
    return {
        "weight_dtype": str(dtype),
        "device": str(device),
        "preserved_nonpersistent_buffers": sorted(saved),
        "fp32_rope_buffers": sorted(n for n in saved if "rotary_emb" in n and "inv_freq" in n),
        "buffer_inventory": buffer_inventory(model),
    }


def verify_saved_safetensors_state(model: Any, folder: Path) -> dict[str, Any]:
    """Verify every logical tensor in `model.state_dict()` against sharded safetensors on disk."""
    import torch
    from safetensors import safe_open

    state = model.state_dict()
    paths: dict[str, Path] = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as reader:
            for key in reader.keys():  # noqa: SIM118 (safe_open is not directly iterable)
                if key in paths:
                    raise AssertionError(f"Duplicate serialized tensor key across shards: {key}")
                paths[key] = shard

    unexpected = sorted(set(paths) - set(state))
    if unexpected:
        raise AssertionError(f"Unexpected serialized keys on disk: {unexpected[:5]}")

    identities: dict[tuple[Any, ...], list[str]] = {}
    for key, tensor in state.items():
        ident = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )
        identities.setdefault(ident, []).append(key)

    tied_aliases: dict[str, str] = {}
    checked = 0
    for key, tensor in state.items():
        saved_key = key
        if key not in paths:
            ident = (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.dtype,
            )
            candidates = [name for name in identities[ident] if name in paths]
            if not candidates:
                raise AssertionError(f"Missing serialized tensor (and no tied alias): {key}")
            saved_key = candidates[0]
            tied_aliases[key] = saved_key
        with safe_open(str(paths[saved_key]), framework="pt", device="cpu") as reader:
            restored = reader.get_tensor(saved_key)
            if restored.dtype != tensor.dtype or not torch.equal(tensor.detach().cpu(), restored):
                raise AssertionError(f"Serialized tensor value/dtype mismatch: {key} (via {saved_key})")
        checked += 1

    return {
        "exact": True,
        "logical_tensors_checked": checked,
        "saved_tensor_count": len(paths),
        "canonical_tied_aliases": tied_aliases,
        "unexpected_saved_keys": [],
    }
