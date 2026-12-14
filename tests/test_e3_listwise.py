from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e3 import listwise_softmax_loss  # noqa: E402


class E3ListwiseTest(unittest.TestCase):
    def test_listwise_loss_prefers_positive(self) -> None:
        aligned = torch.tensor([[4.0, 1.0, 0.0], [1.0, 4.0, 0.0]])
        aligned_mask = torch.tensor(
            [[True, False, False], [False, True, False]]
        )
        misaligned = torch.tensor([[0.0, 4.0, 1.0], [4.0, 0.0, 1.0]])
        aligned_loss = listwise_softmax_loss(aligned, aligned_mask, 0.07)
        misaligned_loss = listwise_softmax_loss(misaligned, aligned_mask, 0.07)
        self.assertLess(float(aligned_loss), float(misaligned_loss))

    def test_multiple_positives_are_allowed(self) -> None:
        logits = torch.tensor([[3.0, 2.0, 0.0]])
        mask = torch.tensor([[True, True, False]])
        loss = listwise_softmax_loss(logits, mask, 0.1)
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
