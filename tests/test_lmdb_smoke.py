from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.manifest import SPLITS, lmdb_split_summary  # noqa: E402


class LMDBSmokeTest(unittest.TestCase):
    def test_all_splits_open_and_have_records(self) -> None:
        for split in SPLITS:
            with self.subTest(split=split):
                summary = lmdb_split_summary(split)
                self.assertGreater(summary["num_samples"], 0)
                self.assertGreater(summary["num_images"], 0)
                self.assertGreater(summary["first_sample"]["image_payload_bytes"], 0)
                self.assertTrue(summary["first_sample"]["text"])


if __name__ == "__main__":
    unittest.main()
