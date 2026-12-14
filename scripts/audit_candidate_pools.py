from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import candidate_cache_path  # noqa: E402

SPLITS = ("train", "valid", "test")
DIRECTIONS = ("t2i", "i2t")


def audit_candidate(path: Path, split: str, direction: str) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing candidate cache: {path}")
    with np.load(path) as cached:
        query_ids = cached["query_ids"]
        candidate_ids = cached["candidate_ids"]
        positive_mask = cached["positive_mask"]
        indices = cached["indices"]
        recall_at_50 = float(cached["recall_at_50"])

    if indices.shape != positive_mask.shape:
        raise ValueError(
            f"Candidate index/mask shape mismatch for {split}/{direction}"
        )
    query_count = int(len(query_ids))
    candidate_count = int(len(candidate_ids))
    return {
        "direction": direction,
        "candidate_cache": path.relative_to(PROJECT_ROOT).as_posix(),
        "query_pool": "texts" if direction == "t2i" else "images",
        "candidate_pool": "images" if direction == "t2i" else "texts",
        "queries": query_count,
        "candidate_pool_size": candidate_count,
        "top50_depth": int(indices.shape[1]),
        "queries_with_positive_in_top50": int(
            np.count_nonzero(positive_mask.any(axis=1))
        ),
        "recall_at_50_percent": round(recall_at_50, 4),
    }


def build_audit() -> Dict[str, Any]:
    splits: Dict[str, Any] = {}
    for split in SPLITS:
        directions = {
            direction: audit_candidate(
                candidate_cache_path(split, direction),
                split,
                direction,
            )
            for direction in DIRECTIONS
        }
        splits[split] = directions

    train_t2i = splits["train"]["t2i"]
    test_t2i = splits["test"]["t2i"]
    train_i2t = splits["train"]["i2t"]
    test_i2t = splits["test"]["i2t"]
    return {
        "experiment": "candidate-pool-direction-audit",
        "source_code": "src/cn_clip_fusion/e2.py::build_candidates",
        "definitions": {
            "text_to_image": (
                "Each caption is a query; the image collection is the "
                "candidate pool."
            ),
            "image_to_text": (
                "Each image is a query; the caption collection is the "
                "candidate pool."
            ),
        },
        "splits": splits,
        "comparison": {
            "t2i_train_vs_test": {
                "candidate_pool_growth_factor": round(
                    train_t2i["candidate_pool_size"]
                    / test_t2i["candidate_pool_size"],
                    4,
                ),
                "query_growth_factor": round(
                    train_t2i["queries"] / test_t2i["queries"],
                    4,
                ),
                "explanation": (
                    "The lower training T2I Top-50 recall is primarily caused "
                    "by searching 29,783 training images instead of 1,000 "
                    "test images. The larger training query collection also "
                    "changes the evaluated query distribution."
                ),
            },
            "i2t_train_vs_test": {
                "candidate_pool_growth_factor": round(
                    train_i2t["candidate_pool_size"]
                    / test_i2t["candidate_pool_size"],
                    4,
                ),
                "query_growth_factor": round(
                    train_i2t["queries"] / test_i2t["queries"],
                    4,
                ),
                "explanation": (
                    "For I2T the candidate pool is the caption collection: "
                    "148,915 training captions versus 5,000 test captions."
                ),
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit query and candidate pools for T2I and I2T"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "data" / "candidate_pool_audit.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = build_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
