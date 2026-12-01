from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e0 import compute_metrics  # noqa: E402


class E0MetricTest(unittest.TestCase):
    def test_perfect_retrieval(self) -> None:
        image_ids = np.asarray([10, 20], dtype=np.int64)
        text_ids = np.asarray([100, 101, 200, 201], dtype=np.int64)
        image_features = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        text_features = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
            dtype=np.float32,
        )
        text_to_image = {100: 10, 101: 10, 200: 20, 201: 20}
        image_to_texts = {10: [100, 101], 20: [200, 201]}
        metrics, _ = compute_metrics(
            image_ids,
            image_features,
            text_ids,
            text_features,
            text_to_image,
            image_to_texts,
        )
        self.assertEqual(metrics["text_to_image"]["R@1"], 100.0)
        self.assertEqual(metrics["image_to_text"]["R@1"], 100.0)
        self.assertEqual(metrics["image_to_text"]["MRR"], 100.0)

    def test_multiple_positive_captions(self) -> None:
        image_ids = np.asarray([10, 20], dtype=np.int64)
        text_ids = np.asarray([100, 101, 200, 201], dtype=np.int64)
        image_features = np.eye(2, dtype=np.float32)
        # Caption 101 is the best positive for image 10 at rank 2.
        text_features = np.asarray(
            [[0.0, 1.0], [0.8, 0.6], [1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        )
        metrics, _ = compute_metrics(
            image_ids,
            image_features,
            text_ids,
            text_features,
            {100: 10, 101: 10, 200: 20, 201: 20},
            {10: [100, 101], 20: [200, 201]},
        )
        self.assertEqual(metrics["image_to_text"]["MRR"], 75.0)


if __name__ == "__main__":
    unittest.main()
