from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e1 import multi_positive_contrastive_loss  # noqa: E402


class E1LossTest(unittest.TestCase):
    def test_duplicate_images_are_treated_as_positives(self) -> None:
        image_ids = torch.tensor([7, 7, 9, 9])
        logits = torch.tensor(
            [
                [5.0, 4.0, 0.0, 0.0],
                [4.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 4.0],
                [0.0, 0.0, 4.0, 5.0],
            ]
        )
        aligned_loss = multi_positive_contrastive_loss(logits, image_ids)
        wrong_logits = torch.eye(4) * 5.0
        wrong_logits[0, 0] = 5.0
        wrong_logits[0, 2] = 4.5
        wrong_loss = multi_positive_contrastive_loss(wrong_logits, image_ids)
        self.assertLess(float(aligned_loss), float(wrong_loss))


if __name__ == "__main__":
    unittest.main()
