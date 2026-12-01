from __future__ import annotations

import importlib
import sys
import unittest


class EnvironmentSmokeTest(unittest.TestCase):
    def test_required_packages(self) -> None:
        expected = {
            "torch": "1.12.1+cu113",
            "torchvision": "0.13.1+cu113",
            "transformers": "4.30.2",
            "timm": "1.0.27",
            "lmdb": "1.3.0",
            "peft": "0.4.0",
            "jieba": "0.42.1",
            "gradio": "4.44.1",
        }
        for name, version in expected.items():
            module = importlib.import_module(name)
            self.assertEqual(getattr(module, "__version__", None), version, name)

    def test_project_prefix_and_cuda(self) -> None:
        import torch

        self.assertIn("CN-CLIP-Fusion", sys.prefix)
        self.assertTrue(torch.cuda.is_available())
        self.assertIn("4060", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    unittest.main()
