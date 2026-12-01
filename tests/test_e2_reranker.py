from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import (  # noqa: E402
    GatedPairReranker,
    _candidate_reranked_ranks,
    pair_features,
)


class E2RerankerTest(unittest.TestCase):
    def test_pair_feature_shape(self) -> None:
        image = torch.randn(7, 8)
        text = torch.randn(7, 8)
        self.assertEqual(tuple(pair_features(image, text).shape), (7, 32))

    def test_reranker_output_and_candidate_rank(self) -> None:
        model = GatedPairReranker(input_dim=32, hidden_dim=8)
        output = model(torch.randn(5, 32))
        self.assertEqual(tuple(output.shape), (5,))
        scores = np.asarray([[0.1, 0.9, 0.2], [0.8, 0.1, 0.2]])
        positive_mask = np.asarray(
            [[False, True, False], [False, False, False]]
        )
        baseline_ranks = np.asarray([10, 7])
        ranks = _candidate_reranked_ranks(scores, positive_mask, baseline_ranks)
        self.assertEqual(ranks.tolist(), [1, 7])


if __name__ == "__main__":
    unittest.main()
