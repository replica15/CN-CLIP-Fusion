from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.closeout import (  # noqa: E402
    _load_e1_rank_reference,
    summarize_rank_changes,
)


class CloseoutAnalysisTest(unittest.TestCase):
    def test_rank_change_counts(self) -> None:
        before = np.asarray([1, 2, 5, 10], dtype=np.int64)
        after = np.asarray([2, 1, 1, 10], dtype=np.int64)
        summary = summarize_rank_changes(before, after)
        self.assertEqual(summary["improved"], 2)
        self.assertEqual(summary["unchanged"], 1)
        self.assertEqual(summary["worsened"], 1)
        self.assertEqual(summary["top1_corrected"], 2)
        self.assertEqual(summary["top1_regressed"], 1)

    def test_invalid_rank_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_rank_changes(
                np.asarray([1, 2]),
                np.asarray([[1, 2]]),
            )

    def test_official_e1_rank_reference_checks_query_order(self) -> None:
        query_ids = np.asarray([101, 102], dtype=np.int64)
        metrics = {
            "count": {"images": 1, "texts": 2},
            "text_to_image": {"R@1": 50.0},
            "image_to_text": {"R@1": 100.0},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "E1_test_official_ranks.npz"
            np.savez_compressed(
                path,
                image_ids=np.asarray([201], dtype=np.int64),
                text_ids=query_ids,
                t2i_ranks=np.asarray([1, 2], dtype=np.int64),
                i2t_ranks=np.asarray([1], dtype=np.int64),
                metrics_json=np.asarray(json.dumps(metrics)),
            )
            loaded = _load_e1_rank_reference(
                split="test",
                direction="t2i",
                expected_query_ids=query_ids,
                reference_root=root,
            )
            np.testing.assert_array_equal(loaded["ranks"], [1, 2])

            wrong_order = _load_e1_rank_reference
            with self.assertRaises(ValueError):
                wrong_order(
                    split="test",
                    direction="t2i",
                    expected_query_ids=np.asarray([102, 101]),
                    reference_root=root,
                )


if __name__ == "__main__":
    unittest.main()
