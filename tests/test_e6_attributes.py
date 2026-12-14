from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e6 import (  # noqa: E402
    extract_attributes,
    fuse_attribute_scores,
    structured_attribute_text,
)


class E6AttributeTest(unittest.TestCase):
    def test_extracts_visual_categories(self) -> None:
        text = "一个穿红色衣服的男孩在厨房里准备食物。"
        attributes = extract_attributes(text)
        self.assertIn("红色", attributes["颜色"])
        self.assertIn("男孩", attributes["人物"])
        self.assertIn("厨房", attributes["场景"])
        self.assertIn("准备", attributes["动作"])

    def test_structured_text_is_stable_and_has_no_duplicates(self) -> None:
        text, fallback = structured_attribute_text(
            "一个粉红色条纹的婴儿穿着蓝色裤子。"
        )
        self.assertFalse(fallback)
        self.assertIn("颜色:粉色 蓝色", text)
        self.assertIn("人物:婴儿", text)
        self.assertIn("图案:条纹", text)
        self.assertEqual(text.count("粉色"), 1)

    def test_zero_attribute_weight_only_changes_scale(self) -> None:
        e5_scores = np.asarray([[0.1, 0.8, -0.2]], dtype=np.float32)
        attribute_scores = np.asarray([[2.0, -1.0, 0.5]], dtype=np.float32)
        fused = fuse_attribute_scores(
            e5_scores,
            attribute_scores,
            attribute_weight=0.0,
        )
        self.assertEqual(
            np.argsort(-fused, axis=1).tolist(),
            np.argsort(-e5_scores, axis=1).tolist(),
        )

    def test_negative_attribute_weight_is_rejected(self) -> None:
        scores = np.ones((1, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            fuse_attribute_scores(scores, scores, attribute_weight=-0.1)


if __name__ == "__main__":
    unittest.main()
