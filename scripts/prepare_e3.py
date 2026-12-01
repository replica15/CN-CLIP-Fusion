from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import build_candidates, prepare_text_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare explicit bidirectional candidate caches for E3"
    )
    parser.add_argument("--splits", default="train,valid")
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--candidate-batch-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = []
    for split in args.splits.split(","):
        split = split.strip()
        if not split:
            continue
        text = prepare_text_features(
            split,
            batch_size=args.text_batch_size,
            force=args.force,
        )
        candidates = [
            build_candidates(
                split,
                direction,
                query_batch_size=args.candidate_batch_size,
                force=args.force,
            )
            for direction in ("i2t", "t2i")
        ]
        results.append({"split": split, "text": text, "candidates": candidates})
    print(json.dumps(results, ensure_ascii=False, indent=2))
