from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e4 import select_e4_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select an E4 hard-negative reranker using validation data only"
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        type=Path,
        default=[PROJECT_ROOT / "experiments" / "E4" / "seed_42"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "data" / "E4_selection.json",
    )
    parser.add_argument("--batch-rows", type=int, default=8192)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = select_e4_checkpoint(
        run_directories=args.run_dirs,
        batch_rows=args.batch_rows,
        output_path=args.output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
