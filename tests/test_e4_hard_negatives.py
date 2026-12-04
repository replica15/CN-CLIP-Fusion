from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e4 import (  # noqa: E402
    hard_negative_sampled_listwise_loss,
    rank_biased_hard_negative_mask,
)


class E4HardNegativeTest(unittest.TestCase):
    def test_keeps_positives_and_hardest_negatives(self) -> None:
        torch.manual_seed(7)
        logits = torch.tensor(
            [[-1.0, 4.0, 3.0, 2.0, 1.0, -2.0]]
        )
        positive_mask = torch.tensor(
            [[True, False, False, False, False, True]]
        )
        selected = rank_biased_hard_negative_mask(
            logits,
            positive_mask,
            hard_negative_count=2,
            random_negative_count=1,
        )
        self.assertTrue(bool(selected[0, 0]))
        self.assertTrue(bool(selected[0, 1]))
        self.assertTrue(bool(selected[0, 2]))
        self.assertTrue(bool(selected[0, 5]))
        self.assertEqual(int(selected.sum().item()), 5)

    def test_sampled_loss_is_finite_with_multiple_positives(self) -> None:
        logits = torch.tensor(
            [
                [3.0, 2.0, 1.0, 0.0],
                [0.0, 1.0, 3.0, 2.0],
            ],
            requires_grad=True,
        )
        positive_mask = torch.tensor(
            [
                [True, True, False, False],
                [False, True, True, False],
            ]
        )
        loss, selected = hard_negative_sampled_listwise_loss(
            logits,
            positive_mask,
            temperature=0.1,
            hard_negative_count=1,
            random_negative_count=1,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(bool(selected[:, :2].all()))
        loss.backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
