from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.manifest import build_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CN-CLIP-Fusion local assets")
    parser.add_argument(
        "--skip-large-hashes",
        action="store_true",
        help="Check sizes and LMDB structure but skip SHA-256 of large files",
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "data" / "asset-manifest.json")
    args = parser.parse_args()

    manifest = build_manifest(include_hashes=not args.skip_large_hashes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    asset_ok = all(item["ok"] for item in manifest["expected_assets"].values())
    split_ok = all(item["num_samples"] > 0 for item in manifest["splits"])
    summary = {
        "asset_ok": asset_ok,
        "split_ok": split_ok,
        "dataset_file_count": manifest["dataset_file_count"],
        "dataset_bytes": manifest["dataset_bytes"],
        "splits": [
            {
                "split": item["split"],
                "num_samples": item["num_samples"],
                "num_images": item["num_images"],
            }
            for item in manifest["splits"]
        ],
        "manifest": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if asset_ok and split_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
