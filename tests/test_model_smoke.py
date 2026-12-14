from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.paths import CLIP_WEIGHT, EXAMPLE_IMAGE, OUTPUTS_ROOT  # noqa: E402


class ModelSmokeTest(unittest.TestCase):
    def test_load_local_weight_and_run_gpu_inference(self) -> None:
        import cn_clip.clip as clip
        from cn_clip.clip import load_from_name

        self.assertTrue(CLIP_WEIGHT.is_file())
        self.assertTrue(EXAMPLE_IMAGE.is_file())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(device, "cuda")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, preprocess = load_from_name(
            str(CLIP_WEIGHT),
            device=device,
            vision_model_name="ViT-B-16",
            text_model_name="RoBERTa-wwm-ext-base-chinese",
            input_resolution=224,
        )
        model.eval()
        labels = ["杰尼龟", "妙蛙种子", "小火龙", "皮卡丘"]
        image = preprocess(Image.open(EXAMPLE_IMAGE)).unsqueeze(0).to(device)
        text = clip.tokenize(labels).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(text)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            logits_per_image = 100.0 * image_features @ text_features.t()
            probs = logits_per_image.softmax(dim=-1)[0]

        values = [float(value) for value in probs.detach().cpu()]
        best_index = max(range(len(values)), key=values.__getitem__)
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        self.assertEqual(labels[best_index], "皮卡丘")
        self.assertGreater(values[3], 0.9)

        OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
        result = {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "labels": dict(zip(labels, values)),
            "best": labels[best_index],
            "peak_allocated_mib": round(peak_mib, 1),
        }
        (OUTPUTS_ROOT / "model_smoke.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main()
