from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .e5 import (
    build_fusion_score_bundle,
    default_checkpoint,
    macro_recall,
    metrics_from_fusion_bundle,
    ranks_from_fusion_bundle,
)
from .paths import DATASET_ROOT, PROJECT_ROOT


CLOSEOUT_RESULTS_ROOT = PROJECT_ROOT / "results" / "data"
E1_RANK_REFERENCE_ROOT = CLOSEOUT_RESULTS_ROOT / "reference"
E5_PRIMARY_SEED = 42
E5_RESIDUAL_WEIGHT = 0.20


def summarize_rank_changes(
    before: np.ndarray,
    after: np.ndarray,
) -> Dict[str, Any]:
    before_values = np.asarray(before, dtype=np.int64)
    after_values = np.asarray(after, dtype=np.int64)
    if before_values.shape != after_values.shape:
        raise ValueError("before and after ranks must have the same shape")
    if before_values.ndim != 1 or len(before_values) == 0:
        raise ValueError("rank arrays must be non-empty and one-dimensional")
    if np.any(before_values < 1) or np.any(after_values < 1):
        raise ValueError("ranks must be positive")
    delta = after_values - before_values
    return {
        "count": int(len(before_values)),
        "improved": int(np.count_nonzero(delta < 0)),
        "unchanged": int(np.count_nonzero(delta == 0)),
        "worsened": int(np.count_nonzero(delta > 0)),
        "top1_corrected": int(
            np.count_nonzero((before_values > 1) & (after_values == 1))
        ),
        "top1_regressed": int(
            np.count_nonzero((before_values == 1) & (after_values > 1))
        ),
        "mean_rank_delta": round(float(delta.mean()), 4),
        "median_rank_delta": float(np.median(delta)),
        "rank_delta_p05": float(np.quantile(delta, 0.05)),
        "rank_delta_p95": float(np.quantile(delta, 0.95)),
    }


def _positive_candidate_ids(candidates: Any) -> np.ndarray:
    has_positive = candidates.positive_mask.any(axis=1)
    positive_positions = np.argmax(candidates.positive_mask, axis=1)
    candidate_ids = candidates.candidate_ids[
        candidates.indices[np.arange(len(candidates.indices)), positive_positions]
    ]
    return np.where(has_positive, candidate_ids, -1).astype(np.int64)


def _selected_examples(
    query_ids: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    positive_candidate_ids: np.ndarray,
    text_by_id: Dict[int, str],
    direction: str,
    limit: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    corrected = np.flatnonzero((before > 1) & (after == 1))[:limit]
    regressed = np.flatnonzero((before == 1) & (after > 1))[:limit]
    improved_large = np.flatnonzero(after < before)[:limit]

    def records(indices: np.ndarray) -> List[Dict[str, Any]]:
        output = []
        for index in indices.tolist():
            record = {
                "query_id": int(query_ids[index]),
                "positive_candidate_id": int(positive_candidate_ids[index]),
                "e1_rank": int(before[index]),
                "e5_rank": int(after[index]),
                "rank_delta": int(after[index] - before[index]),
            }
            if direction == "t2i":
                record["query_text"] = text_by_id.get(int(query_ids[index]))
            output.append(record)
        return output

    return {
        "top1_corrected": records(corrected),
        "top1_regressed": records(regressed),
        "first_improved": records(improved_large),
    }


def _load_text_map() -> Dict[int, str]:
    path = DATASET_ROOT / "processed" / "test_texts.jsonl"
    return {
        int(item["text_id"]): str(item["text"])
        for item in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _load_e1_rank_reference(
    split: str,
    direction: str,
    expected_query_ids: np.ndarray,
    reference_root: Path | None = None,
) -> Dict[str, Any]:
    """Load official E1 ranks and verify query alignment."""

    if direction not in ("t2i", "i2t"):
        raise ValueError(f"Unsupported direction: {direction}")
    path = (
        (reference_root or E1_RANK_REFERENCE_ROOT)
        / f"E1_{split}_official_ranks.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing official E1 rank reference: {path}. "
            "Run scripts/evaluate_e1.py for this split before E5 error analysis."
        )

    with np.load(path) as cached:
        id_key = "text_ids" if direction == "t2i" else "image_ids"
        stored_query_ids = cached[id_key].astype(np.int64)
        rank_key = f"{direction}_ranks"
        ranks = cached[rank_key].astype(np.int64)
        metrics = json.loads(str(cached["metrics_json"]))

    expected = np.asarray(expected_query_ids, dtype=np.int64)
    if not np.array_equal(stored_query_ids, expected):
        raise ValueError(
            f"Official E1 {direction} query ids do not match candidate cache"
        )
    if ranks.shape != expected.shape:
        raise ValueError(
            f"Official E1 {direction} ranks have shape {ranks.shape}, "
            f"expected {expected.shape}"
        )
    return {
        "path": path,
        "ranks": ranks,
        "metrics": metrics,
    }


def analyze_e5_test_errors(
    output_path: Path | None = None,
    reference_root: Path | None = None,
) -> Dict[str, Any]:
    bundle = build_fusion_score_bundle(
        split="test",
        checkpoint=default_checkpoint(E5_PRIMARY_SEED),
        batch_rows=8192,
    )
    e4_ranks = ranks_from_fusion_bundle(bundle, 0.0)
    e5_ranks = ranks_from_fusion_bundle(bundle, E5_RESIDUAL_WEIGHT)
    e4_metrics = metrics_from_fusion_bundle(bundle, 0.0)
    e5_metrics = metrics_from_fusion_bundle(bundle, E5_RESIDUAL_WEIGHT)
    text_map = _load_text_map()
    e1_references = {
        "t2i": _load_e1_rank_reference(
            split="test",
            direction="t2i",
            expected_query_ids=bundle.t2i.query_ids,
            reference_root=reference_root,
        ),
        "i2t": _load_e1_rank_reference(
            split="test",
            direction="i2t",
            expected_query_ids=bundle.i2t.query_ids,
            reference_root=reference_root,
        ),
    }
    direction_records = {}
    for key, direction, candidates in (
        ("t2i", "text_to_image", bundle.t2i),
        ("i2t", "image_to_text", bundle.i2t),
    ):
        e1_reference = e1_references[key]
        before = e1_reference["ranks"]
        after = e5_ranks[f"{key}_ranks"]
        positive_ids = _positive_candidate_ids(candidates)
        direction_records[direction] = {
            "e1_reference": {
                "path": str(e1_reference["path"]),
                "metrics": e1_reference["metrics"],
            },
            "top50_recall": float(candidates.recall_at_k),
            "top50_missing_positive_queries": int(
                np.count_nonzero(~candidates.positive_mask.any(axis=1))
            ),
            "e1_to_e5": summarize_rank_changes(before, after),
            "e4_to_e5": summarize_rank_changes(
                e4_ranks[f"{key}_ranks"],
                after,
            ),
            "examples": _selected_examples(
                candidates.query_ids,
                before,
                after,
                positive_ids,
                text_map,
                key,
            ),
        }
    result = {
        "experiment": "E5-test-error-analysis",
        "analysis_scope": (
            "Fixed primary E5 seed-42 model on test; no parameter selection."
        ),
        "seed": E5_PRIMARY_SEED,
        "residual_weight": E5_RESIDUAL_WEIGHT,
        "test_evaluated_after_selection": True,
        "e4_test_metrics": e4_metrics,
        "e5_test_metrics": e5_metrics,
        "e5_macro_recall": macro_recall(e5_metrics),
        "directions": direction_records,
        "case_selection_note": (
            "Examples are the first matching query IDs, not cherry-picked by "
            "visual appeal."
        ),
        "bundle_seconds": bundle.bundle_seconds,
        "peak_allocated_mib": bundle.peak_allocated_mib,
        "peak_reserved_mib": bundle.peak_reserved_mib,
    }
    destination = output_path or CLOSEOUT_RESULTS_ROOT / "E5_error_analysis.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
