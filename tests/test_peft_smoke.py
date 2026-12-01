from __future__ import annotations

import unittest

import torch


class PEFTSmokeTest(unittest.TestCase):
    def test_lora_wrapper_forward_backward(self) -> None:
        from peft import LoraConfig, LoraModel

        class Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query = torch.nn.Linear(8, 8)

            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return self.query(value)

        config = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["query"],
            lora_dropout=0.0,
            bias="none",
        )
        wrapped = LoraModel(Tiny(), {"default": config}, "default")
        output = wrapped(torch.randn(2, 8))
        output.sum().backward()
        self.assertEqual(tuple(output.shape), (2, 8))
        self.assertGreater(
            sum(p.numel() for p in wrapped.parameters() if p.requires_grad), 0
        )


if __name__ == "__main__":
    unittest.main()
