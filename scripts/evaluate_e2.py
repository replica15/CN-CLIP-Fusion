from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import evaluate_reranker_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the E2 reranker")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", default="test")
    parser.add_argument("--batch-rows", type=int, default=8192)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = [
        evaluate_reranker_split(
            split=split.strip(),
            checkpoint=args.checkpoint,
            batch_rows=args.batch_rows,
        )
        for split in args.splits.split(",")
        if split.strip()
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
