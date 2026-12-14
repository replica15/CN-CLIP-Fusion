from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e5 import (  # noqa: E402
    DEFAULT_RESIDUAL_WEIGHTS,
    E5_SEEDS,
    select_e5_residual_weight,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the E5 residual-fusion weight on validation data only"
    )
    parser.add_argument(
        "--weights",
        default=",".join(str(weight) for weight in DEFAULT_RESIDUAL_WEIGHTS),
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in E5_SEEDS),
    )
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "data" / "E5_selection.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = select_e5_residual_weight(
        seeds=[int(value) for value in args.seeds.split(",") if value.strip()],
        weights=[float(value) for value in args.weights.split(",") if value.strip()],
        batch_rows=args.batch_rows,
        output_path=args.output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
