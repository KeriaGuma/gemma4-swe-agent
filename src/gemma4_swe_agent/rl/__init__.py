"""Tree-structured offline GRPO utilities: prefix-sharing TokenTree and advantage/clipping math."""

from gemma4_swe_agent.rl.grpo import (
    audit_tree_replay_savings,
    compute_group_advantages,
    forced_thinking_stop_mask,
    grpo_clipped_surrogate_weights,
)
from gemma4_swe_agent.rl.token_tree import (
    TokenTree,
    build_tree_attention_masks,
    count_flat_input_tokens,
    make_trees,
)

__all__ = [
    "TokenTree",
    "audit_tree_replay_savings",
    "build_tree_attention_masks",
    "compute_group_advantages",
    "count_flat_input_tokens",
    "forced_thinking_stop_mask",
    "grpo_clipped_surrogate_weights",
    "make_trees",
]
