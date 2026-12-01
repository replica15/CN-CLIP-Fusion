from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import build_candidates, prepare_text_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare E2 feature and candidate caches")
    parser.add_argument("--text-splits", default="train,valid")
    parser.add_argument("--candidate-splits", default="train,valid")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--candidate-batch-size", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    text_results = [
        prepare_text_features(split.strip(), args.batch_size, args.force)
        for split in args.text_splits.split(",")
        if split.strip()
    ]
    candidate_results = []
    for split in args.candidate_splits.split(","):
        split = split.strip()
        if not split:
            continue
        directions = ("i2t",) if split == "train" else ("i2t", "t2i")
        candidate_results.extend(
            build_candidates(
                split,
                direction,
                query_batch_size=args.candidate_batch_size,
                force=args.force,
            )
            for direction in directions
        )
    print(
        json.dumps(
            {"text_features": text_results, "candidates": candidate_results},
            ensure_ascii=False,
            indent=2,
        )
    )
