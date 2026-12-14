from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e4 import evaluate_e4_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an E4 hard-negative reranker"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", default="test")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "data",
    )
    parser.add_argument("--prefix", default="E4")
    parser.add_argument("--batch-rows", type=int, default=8192)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = [
        evaluate_e4_split(
            split=split.strip(),
            checkpoint=args.checkpoint,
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
