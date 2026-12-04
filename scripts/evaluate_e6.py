from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e6 import evaluate_e6_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate E6 attribute fusion with a fixed weight"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--splits", default="test")
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "docs" / "results" / "seeds",
    )
    parser.add_argument("--prefix", default="E6")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = [
        evaluate_e6_split(
            split=split.strip(),
            seed=args.seed,
            attribute_weight=args.weight,
            batch_rows=args.batch_rows,
            output_path=(
                args.output_dir
                / f"{args.prefix}_{split.strip()}_metrics.json"
            ),
        )
        for split in args.splits.split(",")
        if split.strip()
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
