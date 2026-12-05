"""Tests for prefix-sharing TokenTree, GRPO group advantages, thinking-budget masking, and clipped surrogate."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemma4_swe_agent.rl.grpo import (
    audit_tree_replay_savings,
    compute_group_advantages,
    forced_thinking_stop_mask,
    grpo_clipped_surrogate_weights,
)
from gemma4_swe_agent.rl.token_tree import TokenTree, count_flat_input_tokens, make_trees


class TestTreeGRPO(unittest.TestCase):
    def test_token_tree_shares_identical_prefixes_and_preserves_ancestry(self) -> None:
        turn1 = {"prompt": [1, 2, 3, 4], "action": [5, 6]}
        turn2 = {"prompt": [1, 2, 3, 4, 5, 6, 7], "action": [8, 9]}
        turn3 = {"prompt": [1, 2, 99], "action": [10]}

        tree = TokenTree()
        self.assertTrue(tree.insert(turn1, capacity=32))
        self.assertTrue(tree.insert(turn2, capacity=32))
        self.assertTrue(tree.insert(turn3, capacity=32))

        tokens, depths, ends, aligned = tree.linearize()
        # Flat tokens would be (4+1) + (7+1) + (3+0) = 16; shared trie is only 9 unique positions!
        self.assertEqual(count_flat_input_tokens([turn1, turn2, turn3]), 16)
        self.assertEqual(len(tokens), 9)
        self.assertEqual(len(aligned), 3)

        # Verify preorder ancestor intervals: turn3 branch must not see turn1/turn2 suffix nodes
        t1_pos = aligned[0][1]
        t3_pos = aligned[2][1]
        self.assertEqual([tokens[i] for i in t1_pos], [4, 5])
        self.assertEqual([tokens[i] for i in t3_pos], [99])
        # Root token (index 0) must cover all nodes
        self.assertEqual(ends[0], len(tokens))
        # Turn 1 action start depth equals len(prompt)-1 == 3
        self.assertEqual(depths[t1_pos[0]], 3)

        # Capacity splitting yields multiple trees cleanly
        trees = list(make_trees([turn1, turn2, turn3], capacity=8))
        self.assertEqual(len(trees), 2)

    def test_group_advantages_zero_mean_and_mixed_binary_validation(self) -> None:
        adv = compute_group_advantages([1, 0, 0, 1], std_epsilon=1e-4)
        self.assertAlmostEqual(sum(adv), 0.0, places=9)
        self.assertGreater(adv[0], 0.0)
        self.assertLess(adv[1], 0.0)

        with self.assertRaises(ValueError):
            compute_group_advantages([1, 1, 1, 1], require_mixed_binary=True)

    def test_forced_thinking_stop_mask_only_masks_budget_exhausted_close(self) -> None:
        OPEN, CLOSE = 100, 101
        # Natural early close (spent 2 < budget 4) -> not forced
        mask_natural = forced_thinking_stop_mask(
            prompt_tokens=[1, 2, OPEN],
            action_tokens=[10, 11, CLOSE, 20],
            opening_token=OPEN,
            closing_token=CLOSE,
            thinking_budget=4,
        )
        self.assertEqual(mask_natural, [False, False, False, False])

        # Budget-forced close (spent 3 >= budget-1 == 3) -> forced=True on CLOSE token only
        mask_forced = forced_thinking_stop_mask(
            prompt_tokens=[1, 2, OPEN],
            action_tokens=[10, 11, 12, CLOSE, 20],
            opening_token=OPEN,
            closing_token=CLOSE,
            thinking_budget=4,
        )
        self.assertEqual(mask_forced, [False, False, False, True, False])

    def test_grpo_clipped_surrogate_and_tree_savings_audit(self) -> None:
        res = grpo_clipped_surrogate_weights(
            current_logprobs=[-1.0, -0.5, -2.0],
            behavior_logprobs=[-1.0, -1.2, -2.0],
            valid_mask=[True, True, False],
            advantage=1.0,
            denominator=10.0,
            ratio_clip=0.2,
        )
        # Token 1 has ratio = exp(0.7) ~= 2.01 > 1.2 -> clipped!
        self.assertEqual(res["clipped_tokens"], 1)
        self.assertEqual(res["valid_tokens"], 2)
        self.assertEqual(res["coefficients"][1], 0.0)
        self.assertEqual(res["coefficients"][2], 0.0)
        self.assertTrue(math.isclose(res["coefficients"][0], 0.1))

        savings = audit_tree_replay_savings(
            [
                {
                    "turns": [
                        {"prompt": [1, 2, 3, 4], "action": [5, 6]},
                        {"prompt": [1, 2, 3, 4, 5, 6, 7], "action": [8, 9]},
                    ]
                }
            ],
            tree_capacity=64,
            block_size=8,
        )
        self.assertGreater(savings["compression_ratio"], 1.5)


if __name__ == "__main__":
    unittest.main()
