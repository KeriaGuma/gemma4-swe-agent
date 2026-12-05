"""Prefix-sharing token tree construction and preorder interval attention masks for multi-turn RL.

Multiple turns from the same trajectory share exact token-identical prefixes in
a trie (`TokenTree`). Linearizing in DFS preorder assigns each node an interval
`[idx, end)` such that node `k` is an ancestor of query `q` iff `k <= q < end[k]`.
For sliding-window attention layers (e.g., Gemma-4 local attention), ancestor
visibility is further restricted by `(depth[q] - depth[k]) < window`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any


class TokenTree:
    """Exact token-prefix trie packing multi-turn agent sequences within a fixed token capacity."""

    def __init__(self) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.tokens: list[int] = []
        self.depths: list[int] = []
        self.actions: list[tuple[dict[str, Any], list[int]]] = []

    def insert(self, turn: dict[str, Any], capacity: int) -> bool:
        """Insert a `(prompt, action)` turn if its unshared suffix fits inside `capacity`."""
        sequence = list(turn["prompt"]) + list(turn["action"])[:-1]
        if not sequence:
            raise ValueError("Turn must contain at least one prompt token")
        node = 0
        path: list[int] = []
        for token in sequence:
            child = self.children[node].get(token)
            if child is None:
                break
            node = child
            path.append(node)
        if len(self.tokens) + len(sequence) - len(path) > capacity:
            return False
        for depth in range(len(path), len(sequence)):
            token = sequence[depth]
            child = len(self.children)
            self.children[node][token] = child
            self.children.append({})
            self.tokens.append(token)
            self.depths.append(depth)
            path.append(child)
            node = child
        self.actions.append((turn, path[len(turn["prompt"]) - 1 :]))
        return True

    def linearize(self) -> tuple[list[int], list[int], list[int], list[tuple[dict[str, Any], list[int]]]]:
        """Return `(tokens, depths, subtree_ends, aligned_actions)` in DFS preorder."""
        order: list[int] = []
        ends: list[int] = []
        stack: list[tuple[int, int | None]] = [
            (child, None) for child in reversed(list(self.children[0].values()))
        ]
        while stack:
            node, end_marker = stack.pop()
            if end_marker is not None:
                ends[end_marker] = len(order)
                continue
            index = len(order)
            order.append(node)
            ends.append(0)
            stack.append((node, index))
            stack.extend((child, None) for child in reversed(list(self.children[node].values())))
        positions = {node: idx for idx, node in enumerate(order)}
        return (
            [self.tokens[node - 1] for node in order],
            [self.depths[node - 1] for node in order],
            ends,
            [(turn, [positions[node] for node in path]) for turn, path in self.actions],
        )


def make_trees(turns: Sequence[dict[str, Any]], capacity: int) -> Iterator[TokenTree]:
    """Partition an ordered list of turns into capacity-bounded prefix-sharing `TokenTree` packs."""
    tree = TokenTree()
    for turn in turns:
        if not tree.insert(turn, capacity):
            if not tree.actions:
                raise ValueError("Single turn exceeds tree capacity")
            yield tree
            tree = TokenTree()
            if not tree.insert(turn, capacity):
                raise ValueError("Single turn exceeds tree capacity")
    if tree.actions:
        yield tree


def count_flat_input_tokens(turns: Sequence[dict[str, Any]]) -> int:
    """Count total input positions required if each turn were replayed independently without tree sharing."""
    return sum(len(turn["prompt"]) + len(turn["action"]) - 1 for turn in turns)


def build_tree_attention_masks(
    depths: Sequence[int],
    ends: Sequence[int],
    window: int,
    device: Any = "cpu",
) -> dict[str, Any]:
    """Construct aligned full-attention and sliding-window boolean masks from a linearized `TokenTree`."""
    import torch

    size = len(depths)
    padded = (size + 7) // 8 * 8
    order = torch.arange(size, device=device)
    depth = torch.tensor(depths, device=device)
    stop = torch.tensor(ends, device=device)
    # Maintain 8-element aligned row stride for efficient SDPA kernels.
    full = torch.empty((1, 1, size, padded), dtype=torch.bool, device=device)[..., :size]
    local = torch.empty((1, 1, size, padded), dtype=torch.bool, device=device)[..., :size]
    for lo in range(0, size, 512):
        hi = min(lo + 512, size)
        query = order[lo:hi, None]
        allowed = (order[None, :] <= query) & (query < stop[None, :])
        full[0, 0, lo:hi] = allowed
        local[0, 0, lo:hi] = allowed & ((depth[lo:hi, None] - depth[None, :]) < window)
    return {"full_attention": full, "sliding_attention": local}
