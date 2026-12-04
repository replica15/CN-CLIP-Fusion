from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.closeout import summarize_rank_changes  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
