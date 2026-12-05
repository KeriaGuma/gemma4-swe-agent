"""Block-diagonal causal and sliding-window attention masks for packed multi-record batches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from gemma4_swe_agent.training.policy_ce import IGNORE_INDEX, active_count, reduce_mean_losses


def build_packed_attention_masks(lengths: Sequence[int], window: int, device: Any = "cpu") -> dict[str, Any]:
    """Construct exact full-attention and sliding-window causal boolean masks for packed segments."""
    import torch

    total = sum(lengths)
    full = torch.zeros((1, 1, total, total), dtype=torch.bool, device=device)
    local = torch.zeros_like(full)
    offset = 0
    for length in lengths:
        key = torch.arange(length, device=device)[None, :]
        for start in range(0, length, 512):
            end = min(start + 512, length)
            query = torch.arange(start, end, device=device)[:, None]
            causal = key <= query
            full[0, 0, offset + start : offset + end, offset : offset + length] = causal
            local[0, 0, offset + start : offset + end, offset : offset + length] = causal & (key > query - window)
        offset += length
    return {"full_attention": full, "sliding_attention": local}


def hidden_forward(model: Any, batch: dict[str, Any], attention: dict[str, Any]) -> Any:
    """Run the base transformer body with packed position IDs and dual attention masks."""
    base = model.get_base_model()
    result = base.model(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=attention,
        packed_seq_lengths=batch["packed_seq_lengths"],
        use_cache=False,
        return_dict=True,
    )
    hidden = result.last_hidden_state
    if hidden.shape[:2] != batch["input_ids"].shape:
        raise ValueError("hidden_state_shape_mismatch")
    return hidden


def make_packed_batch(
    rows: Sequence[dict[str, Any]],
    pack: dict[str, Any],
    device: Any = "cuda",
) -> tuple[dict[str, Any], list[int]]:
    """Assemble a packed tensor batch and verify every segment boundary against its frozen plan."""
    import torch

    if len(rows) != len(pack["segments"]):
        raise ValueError("pack_member_mismatch")
    ids: list[int] = []
    labels: list[int] = []
    positions: list[int] = []
    lengths: list[int] = []
    counts: list[int] = []
    for row, segment in zip(rows, pack["segments"], strict=True):
        length = len(row["input_ids"])
        count = active_count(row)
        if (
            row["record_id"] != segment["record_id"]
            or segment["start"] != len(ids)
            or segment["length"] != length
            or segment["end"] != len(ids) + length
            or segment["supervised_tokens"] != count
        ):
            raise ValueError("pack_segment_changed")
        ids.extend(row["input_ids"])
        labels.extend(row["labels"])
        positions.extend(range(length))
        lengths.append(length)
        counts.append(count)
    if len(ids) != pack["tokens"] or pack["group_supervised_tokens"] < sum(counts):
        raise ValueError("invalid_pack_token_count")
    batch = {
        "input_ids": torch.tensor([ids], dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "position_ids": torch.tensor([positions], dtype=torch.long, device=device),
        "packed_seq_lengths": torch.tensor(lengths, dtype=torch.int32, device=device),
    }
    return batch, counts


def forward_pooled_ce_loss(
    model: Any,
    batch: dict[str, Any],
    counts: Sequence[int],
    denominator: int,
) -> tuple[Any, list[float]]:
    """Compute segment fused CE losses weighted by `n_i / N_update` without task-quota distortion."""
    import torch
    from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss

    base = model.get_base_model()
    weight = base.lm_head.weight
    if weight.requires_grad or getattr(base.lm_head, "bias", None) is not None:
        raise ValueError("expected_frozen_biasless_native_lm_head")
    config = base.config.get_text_config()
    lengths = batch["packed_seq_lengths"].tolist()
    if len(lengths) != len(counts):
        raise ValueError("segment_count_mismatch")
    attention = build_packed_attention_masks(lengths, config.sliding_window, batch["input_ids"].device)
    losses: list[Any] = []
    offset = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = hidden_forward(model, batch, attention)
        for length, count in zip(lengths, counts, strict=True):
            target = batch["labels"][:, offset : offset + length]
            if target[0, 0].item() != IGNORE_INDEX or (target[:, 1:] != IGNORE_INDEX).sum().item() != count:
                raise ValueError("segment_boundary_or_target_count_changed")
            loss = unsloth_fused_ce_loss(
                trainer=None,
                hidden_states=hidden[:, offset : offset + length, :].contiguous(),
                lm_head_weight=weight,
                lm_head_bias=None,
                labels=target.contiguous(),
                logit_softcapping=config.final_logit_softcapping,
                target_gb=1,
                shift_labels=True,
            )
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("invalid_fused_segment_loss")
            losses.append(loss.float())
            offset += length
        if offset != hidden.shape[1]:
            raise ValueError("hidden_segment_length_mismatch")
        contribution = reduce_mean_losses(losses, counts, denominator)
    return contribution, [loss.detach().item() for loss in losses]
