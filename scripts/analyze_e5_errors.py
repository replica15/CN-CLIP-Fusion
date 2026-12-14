from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.closeout import analyze_e5_test_errors  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze fixed E5 rank changes on the test split"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "data" / "E5_error_analysis.json",
    )
    parser.add_argument(
        "--e1-reference-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "data" / "reference",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = analyze_e5_test_errors(
        output_path=args.output,
        reference_root=args.e1_reference_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
