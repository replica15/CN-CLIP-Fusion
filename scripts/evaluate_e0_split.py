from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e1 import evaluate_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the unadapted text tower")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = evaluate_split(
        split=args.split,
        checkpoint=None,
        batch_size=args.batch_size,
        output_path=PROJECT_ROOT / "results" / "data" / f"E0_{args.split}_metrics.json",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
