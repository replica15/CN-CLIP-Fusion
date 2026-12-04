from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e5 import fuse_residual_scores, zscore_rows  # noqa: E402


class E5FusionTest(unittest.TestCase):
    def test_row_zscore_has_zero_mean_and_unit_std(self) -> None:
        scores = np.asarray(
            [[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]],
            dtype=np.float32,
        )
        normalized = zscore_rows(scores)
        np.testing.assert_allclose(normalized[0].mean(), 0.0, atol=1e-6)
        np.testing.assert_allclose(normalized[0].std(), 1.0, atol=1e-6)
        np.testing.assert_allclose(normalized[1], 0.0)

    def test_positive_weight_preserves_baseline_prior(self) -> None:
        reranker = np.zeros((1, 4), dtype=np.float32)
        baseline = np.asarray([[4.0, 3.0, 2.0, 1.0]], dtype=np.float32)
        fused_without_prior = fuse_residual_scores(
            reranker,
            baseline,
            residual_weight=0.0,
        )
        fused_with_prior = fuse_residual_scores(
            reranker,
            baseline,
            residual_weight=0.5,
        )
        expected = [[0, 1, 2, 3]]
        self.assertEqual(
            np.argsort(-fused_without_prior, axis=1).tolist(),
            expected,
        )
        self.assertEqual(
            np.argsort(-fused_with_prior, axis=1).tolist(),
            expected,
        )
        self.assertGreater(fused_with_prior[0, 0], fused_with_prior[0, 3])

    def test_invalid_weight_is_rejected(self) -> None:
        scores = np.ones((1, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            fuse_residual_scores(scores, scores, residual_weight=-0.1)


if __name__ == "__main__":
    unittest.main()
