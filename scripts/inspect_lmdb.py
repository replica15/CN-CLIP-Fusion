from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.manifest import SPLITS, lmdb_split_summary  # noqa: E402


if __name__ == "__main__":
    print(json.dumps([lmdb_split_summary(split) for split in SPLITS], ensure_ascii=False, indent=2))
