"""Progressive LoRA post-training utilities: token-level CE, prefix coalescing, packing, and rank-additive adapters."""

from gemma4_swe_agent.training.loss_mask import (
    audit_supervision_boundaries,
    find_subsequence_spans,
    mask_empty_thought_boundaries,
    mask_noisy_spans,
)
from gemma4_swe_agent.training.lr_schedule import apply_learning_rate, learning_rate
from gemma4_swe_agent.training.policy_ce import (
    IGNORE_INDEX,
    LOSS_NAME,
    active_count,
    bind_group,
    binding_digest,
    mean_coefficients,
    plan_balanced_training,
    plan_epoch,
    plan_fixed_update_training,
    plan_training,
    reduce_mean_losses,
    validate_epoch_layout,
    validate_layout,
)
from gemma4_swe_agent.training.prefix_coalesce import coalesce_exact_prefixes

__all__ = [
    "IGNORE_INDEX",
    "LOSS_NAME",
    "active_count",
    "apply_learning_rate",
    "audit_supervision_boundaries",
    "bind_group",
    "binding_digest",
    "coalesce_exact_prefixes",
    "find_subsequence_spans",
    "learning_rate",
    "mask_empty_thought_boundaries",
    "mask_noisy_spans",
    "mean_coefficients",
    "plan_balanced_training",
    "plan_epoch",
    "plan_fixed_update_training",
    "plan_training",
    "reduce_mean_losses",
    "validate_epoch_layout",
    "validate_layout",
]
