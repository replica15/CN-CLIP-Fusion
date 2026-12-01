from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import select_reranker_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select an E2 reranker checkpoint using validation data only"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "E2" / "bce" / "checkpoints",
    )
    parser.add_argument("--batch-rows", type=int, default=8192)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = select_reranker_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        batch_rows=args.batch_rows,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
