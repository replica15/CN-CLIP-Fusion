from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e6 import prepare_attribute_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare E6 structured-attribute text features"
    )
    parser.add_argument("--splits", default="valid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = [
        prepare_attribute_features(
            split=split.strip(),
            batch_size=args.batch_size,
            force=args.force,
        )
        for split in args.splits.split(",")
        if split.strip()
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
