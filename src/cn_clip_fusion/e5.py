from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

from .e0 import _rank_summary, compute_metrics
from .e1 import load_image_cache
from .e2 import (
    CandidateData,
    _annotation_maps,
    _candidate_reranked_ranks,
    _score_candidate_pairs,
    load_candidates,
    load_reranker,
    load_text_features,
)
from .paths import PROJECT_ROOT


E5_SEEDS = (42, 43, 44)
E5_ROOT = PROJECT_ROOT / "experiments" / "E5"
E5_RESULTS_ROOT = PROJECT_ROOT / "docs" / "results"
E5_CHECKPOINTS = {
    42: PROJECT_ROOT / "artifacts" / "rerankers" / "e4_hard_negatives" / "final.pt",
    43: PROJECT_ROOT / "artifacts" / "rerankers" / "e4_hard_negatives" / "seed_43.pt",
    44: PROJECT_ROOT / "artifacts" / "rerankers" / "e4_hard_negatives" / "seed_44.pt",
}
DEFAULT_RESIDUAL_WEIGHTS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0)
DIRECTIONS = ("text_to_image", "image_to_text")
METRICS = ("R@1", "R@5", "R@10", "MRR")


@dataclass
class FusionScoreBundle:
    split: str
    checkpoint: Path
    baseline_metrics: Dict[str, Any]
    baseline_ranks: Dict[str, np.ndarray]
    i2t: CandidateData
    t2i: CandidateData
    i2t_reranker_scores: np.ndarray
    t2i_reranker_scores: np.ndarray
    image_cache: Path
    text_cache: Path
    bundle_seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float


def default_checkpoint(seed: int) -> Path:
    try:
        return E5_CHECKPOINTS[seed]
    except KeyError as error:
        raise ValueError(f"Unsupported E5 seed: {seed}") from error


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def zscore_rows(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32)
    centered = values - values.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return centered / np.maximum(scale, eps)


def fuse_residual_scores(
    reranker_scores: np.ndarray,
    baseline_scores: np.ndarray,
    residual_weight: float,
) -> np.ndarray:
    if reranker_scores.shape != baseline_scores.shape:
        raise ValueError("reranker and baseline score arrays must match")
    if not np.isfinite(residual_weight) or residual_weight < 0:
        raise ValueError("residual weight must be finite and non-negative")
    return (
        zscore_rows(reranker_scores)
        + float(residual_weight) * zscore_rows(baseline_scores)
    )


def build_fusion_score_bundle(
    split: str,
    checkpoint: Path,
    batch_rows: int = 8192,
) -> FusionScoreBundle:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    model = load_reranker(checkpoint, device)
    text_to_image, image_to_texts = _annotation_maps(split)
    image_ids, image_features, image_cache = load_image_cache(split)
    text_ids, text_features, text_cache = load_text_features(split)
    baseline_metrics, baseline_ranks = compute_metrics(
        image_ids,
        image_features.astype(np.float32),
        text_ids,
        text_features.astype(np.float32),
        text_to_image,
        image_to_texts,
    )
    i2t = load_candidates(split, "i2t")
    t2i = load_candidates(split, "t2i")
    i2t_scores = _score_candidate_pairs(
        model,
        i2t.query_features,
        i2t.candidate_features,
        i2t.indices,
        device,
        "i2t",
        batch_rows,
    )
    t2i_scores = _score_candidate_pairs(
        model,
        t2i.query_features,
        t2i.candidate_features,
        t2i.indices,
        device,
        "t2i",
        batch_rows,
    )
    return FusionScoreBundle(
        split=split,
        checkpoint=checkpoint,
        baseline_metrics=baseline_metrics,
        baseline_ranks=baseline_ranks,
        i2t=i2t,
        t2i=t2i,
        i2t_reranker_scores=i2t_scores,
        t2i_reranker_scores=t2i_scores,
        image_cache=image_cache,
        text_cache=text_cache,
        bundle_seconds=round(time.perf_counter() - start, 3),
        peak_allocated_mib=(
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        ),
        peak_reserved_mib=(
            round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        ),
    )


def ranks_from_fusion_bundle(
    bundle: FusionScoreBundle,
    residual_weight: float,
) -> Dict[str, np.ndarray]:
    i2t_fused = fuse_residual_scores(
        bundle.i2t_reranker_scores,
        bundle.i2t.scores,
        residual_weight,
    )
    t2i_fused = fuse_residual_scores(
        bundle.t2i_reranker_scores,
        bundle.t2i.scores,
        residual_weight,
    )
    return {
        "i2t_ranks": _candidate_reranked_ranks(
            i2t_fused,
            bundle.i2t.positive_mask,
            bundle.baseline_ranks["i2t_ranks"],
        ),
        "t2i_ranks": _candidate_reranked_ranks(
            t2i_fused,
            bundle.t2i.positive_mask,
            bundle.baseline_ranks["t2i_ranks"],
        ),
    }


def metrics_from_fusion_bundle(
    bundle: FusionScoreBundle,
    residual_weight: float,
) -> Dict[str, Any]:
    ranks = ranks_from_fusion_bundle(bundle, residual_weight)
    return {
        "count": bundle.baseline_metrics["count"],
        "text_to_image": _rank_summary(ranks["t2i_ranks"]),
        "image_to_text": _rank_summary(ranks["i2t_ranks"]),
    }


def macro_recall(metrics: Dict[str, Any]) -> float:
    return sum(
        float(metrics[direction][metric])
        for direction in DIRECTIONS
        for metric in ("R@1", "R@5", "R@10")
    ) / 6.0


def _metric_delta(metrics: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Any]:
    return {
        direction: {
            metric: round(
                float(metrics[direction][metric])
                - float(reference[direction][metric]),
                4,
            )
            for metric in METRICS
        }
        for direction in DIRECTIONS
    }


def evaluate_e5_split(
    split: str,
    seed: int,
    residual_weight: float,
    batch_rows: int = 8192,
    output_path: Path | None = None,
    checkpoint: Path | None = None,
) -> Dict[str, Any]:
    checkpoint_path = checkpoint or default_checkpoint(seed)
    start = time.perf_counter()
    bundle = build_fusion_score_bundle(
        split=split,
        checkpoint=checkpoint_path,
        batch_rows=batch_rows,
    )
    pure_e4 = metrics_from_fusion_bundle(bundle, 0.0)
    fused = metrics_from_fusion_bundle(bundle, residual_weight)
    official_baseline_path = E5_RESULTS_ROOT / f"E1_{split}_metrics.json"
    if official_baseline_path.is_file():
        baseline = json.loads(
            official_baseline_path.read_text(encoding="utf-8")
        )["metrics"]
        comparison_reference = "E1 official metrics"
    else:
        baseline = bundle.baseline_metrics
        comparison_reference = "E1 metrics recomputed from cached features"

    result = {
        "experiment": "E5-row-zscore-residual-fusion",
        "split": split,
        "seed": seed,
        "checkpoint": _relative_path(checkpoint_path),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),
        "image_cache": _relative_path(bundle.image_cache),
        "text_cache": _relative_path(bundle.text_cache),
        "fusion": {
            "method": "per-query z-score residual fusion",
            "formula": "z(E4_reranker_logits) + weight * z(E1_top50_scores)",
            "residual_weight": residual_weight,
        },
        "top50_recall": {
            "text_to_image": bundle.t2i.recall_at_k,
            "image_to_text": bundle.i2t.recall_at_k,
        },
        "baseline": baseline,
        "comparison_reference": comparison_reference,
        "pure_e4": pure_e4,
        "reranked": fused,
        "delta_vs_E1": _metric_delta(fused, baseline),
        "delta_vs_E4": _metric_delta(fused, pure_e4),
        "bundle_seconds": bundle.bundle_seconds,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "peak_allocated_mib": bundle.peak_allocated_mib,
        "peak_reserved_mib": bundle.peak_reserved_mib,
    }
    destination = output_path or E5_RESULTS_ROOT / f"E5_{split}_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _normalize_weights(weights: Iterable[float]) -> Tuple[float, ...]:
    normalized = tuple(sorted({round(float(weight), 8) for weight in weights}))
    if not normalized or normalized[0] < 0:
        raise ValueError("residual weights must be non-empty and non-negative")
    return normalized


def select_e5_residual_weight(
    seeds: Iterable[int] = E5_SEEDS,
    weights: Iterable[float] = DEFAULT_RESIDUAL_WEIGHTS,
    batch_rows: int = 8192,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    seed_list = tuple(int(seed) for seed in seeds)
    weight_list = _normalize_weights(weights)
    bundles = {
        seed: build_fusion_score_bundle(
            "valid",
            default_checkpoint(seed),
            batch_rows=batch_rows,
        )
        for seed in seed_list
    }
    candidates: List[Dict[str, Any]] = []
    for weight in weight_list:
        seed_metrics = {}
        macro_values = []
        for seed in seed_list:
            metrics = metrics_from_fusion_bundle(bundles[seed], weight)
            macro = macro_recall(metrics)
            macro_values.append(macro)
            seed_metrics[str(seed)] = {
                "macro_recall": round(macro, 4),
                "metrics": metrics,
            }
        candidates.append(
            {
                "residual_weight": weight,
                "mean_macro_recall": round(float(np.mean(macro_values)), 4),
                "seeds": seed_metrics,
            }
        )
    selected = max(
        candidates,
        key=lambda item: (
            item["mean_macro_recall"],
            -item["residual_weight"],
        ),
    )
    pure_e4 = next(
        candidate
        for candidate in candidates
        if candidate["residual_weight"] == 0.0
    )
    result = {
        "experiment": "E5-residual-weight-selection",
        "selection_split": "valid",
        "selection_metric": (
            "mean over seeds of bidirectional R@1/R@5/R@10 macro recall"
        ),
        "weight_grid": list(weight_list),
        "selected": selected,
        "mean_delta_vs_pure_e4": round(
            selected["mean_macro_recall"] - pure_e4["mean_macro_recall"],
            4,
        ),
        "candidates": candidates,
        "checkpoints": {
            str(seed): {
                "path": _relative_path(default_checkpoint(seed)),
                "sha256": _sha256_file(default_checkpoint(seed)),
                "bundle_seconds": bundles[seed].bundle_seconds,
                "peak_allocated_mib": bundles[seed].peak_allocated_mib,
                "peak_reserved_mib": bundles[seed].peak_reserved_mib,
            }
            for seed in seed_list
        },
    }
    destination = output_path or E5_RESULTS_ROOT / "E5_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
