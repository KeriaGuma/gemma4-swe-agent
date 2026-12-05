"""Gate-enforced progressive SFT training loop with pooled token-CE accumulation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from gemma4_swe_agent.training.lr_schedule import apply_learning_rate
from gemma4_swe_agent.training.packed_attention import forward_pooled_ce_loss, make_packed_batch
from gemma4_swe_agent.training.policy_ce import LOSS_NAME, binding_digest, validate_layout

REQUIRED_PREFLIGHT_GATES = (
    "native_dataset_SHA_verified",
    "all_policy_targets_covered_once",
    "native_HTTP_parser_and_mask_passed",
    "fresh_base_and_initial_adapter_verified",
    "GPU_pooled_CE_and_accumulated_gradient_equivalence_passed",
    "GPU_bidirectional_attention_isolation_passed",
    "GPU_longest_pack_FB_passed",
    "initial_native_adapter_export_passed",
)


def train_progressive_epoch(
    model: Any,
    optimizer: Any,
    rows: Sequence[dict[str, Any]],
    layout: dict[str, Any],
    gate_report: dict[str, Any],
    *,
    device: str = "cuda:0",
    peak_lr: float = 3e-6,
    warmup_updates: int = 3,
    grad_clip: float = 1.0,
    require_frozen_parent: bool = True,
    on_update: Callable[[dict[str, Any]], None] | None = None,
    clear_cache_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute one gate-verified epoch of pooled-denominator progressive LoRA training."""
    if not all(gate_report.get(name) is True for name in REQUIRED_PREFLIGHT_GATES):
        missing = [name for name in REQUIRED_PREFLIGHT_GATES if gate_report.get(name) is not True]
        raise ValueError(f"preflight_gates_incomplete: {missing}")
    if require_frozen_parent and gate_report.get("frozen_parent_loaded") is not True:
        raise ValueError("frozen_parent_adapter_required")
    if (
        gate_report.get("dataset_binding_SHA") != binding_digest(list(rows))
        or gate_report.get("layout_binding_SHA") != binding_digest(layout)
    ):
        raise ValueError("preflight_receipts_must_bind_actual_dataset_and_layout")

    validate_layout(rows, layout)
    import torch

    by_id = {row["record_id"]: row for row in rows}
    parameters = [param for param in model.parameters() if param.requires_grad]
    if not parameters:
        raise ValueError("no_trainable_parameters")

    consumed: list[str] = []
    epochs_consumed: list[list[str]] = []
    total_updates = len(layout["groups"])
    updates_per_epoch = len(layout["epoch_layouts"][0]["groups"])

    for step, group in enumerate(layout["groups"], start=1):
        used_lr = apply_learning_rate(
            optimizer,
            step,
            total_updates=total_updates,
            warmup_updates=warmup_updates,
            peak_lr=peak_lr,
        )
        optimizer.zero_grad(set_to_none=True)
        objective = 0.0
        for pack in group["packs"]:
            members = [by_id[segment["record_id"]] for segment in pack["segments"]]
            batch, counts = make_packed_batch(members, pack, device)
            contribution, _ = forward_pooled_ce_loss(model, batch, counts, group["supervised_tokens"])
            contribution.backward()
            objective += float(contribution.detach().item())
            consumed.extend(row["record_id"] for row in members)
            del contribution, batch
            if clear_cache_fn is not None:
                clear_cache_fn()

        # Gradients already carry the exact 1 / N_update token weight; never divide by pack count.
        grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True))
        if grad_norm <= 0.0:
            raise AssertionError("Zero trainable gradient norm; refusing optimizer step")
        optimizer.step()

        if on_update is not None:
            on_update(
                {
                    "step": step,
                    "loss_name": LOSS_NAME,
                    "token_mean_CE": objective,
                    "supervised_tokens": group["supervised_tokens"],
                    "packs": len(group["packs"]),
                    "gradient_norm": grad_norm,
                    "records_consumed": len(consumed),
                    "learning_rate": used_lr,
                    "epoch": (step - 1) // updates_per_epoch + 1,
                    "step_in_epoch": (step - 1) % updates_per_epoch + 1,
                }
            )

        if step % updates_per_epoch == 0:
            epoch_keys = consumed[-len(rows) :]
            if len(epoch_keys) != len(rows) or len(set(epoch_keys)) != len(rows) or set(epoch_keys) != set(by_id):
                raise AssertionError("epoch_record_coverage_invariant_violated")
            epochs_consumed.append(epoch_keys)

    optimizer.zero_grad(set_to_none=True)
    return {
        "loss_name": LOSS_NAME,
        "optimizer_updates": total_updates,
        "consumed_record_ids": consumed,
        "epochs_completed": len(epochs_consumed),
        "each_record_consumed_once_per_epoch": True,
        "consumption_count_per_record": 1,
        "consumed_record_ids_by_epoch": epochs_consumed,
    }
