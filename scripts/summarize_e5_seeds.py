from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "data"
SEED_RESULTS = RESULTS / "seeds"
FUSION_ARTIFACT = PROJECT_ROOT / "artifacts" / "fusion" / "e5_residual"
SEEDS = (42, 43, 44)
SPLITS = ("valid", "test")
DIRECTIONS = ("text_to_image", "image_to_text")
METRICS = ("R@1", "R@5", "R@10", "MRR")
T_CRITICAL_95_DF2 = 4.302652729696142


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values) / (len(values) - 1)
    )


def interval(values: list[float]) -> tuple[float, float, float, float]:
    center = mean(values)
    std = sample_std(values)
    half_width = T_CRITICAL_95_DF2 * std / math.sqrt(len(values))
    return center, std, center - half_width, center + half_width


def aggregate(
    values: list[float],
    e1_baseline: float,
    pure_e4_values: list[float],
) -> dict:
    center, std, lower, upper = interval(values)
    deltas = [
        value - reference
        for value, reference in zip(values, pure_e4_values)
    ]
    delta_center, delta_std, delta_lower, delta_upper = interval(deltas)
    return {
        "values": [round(value, 4) for value in values],
        "mean": round(center, 4),
        "sample_std": round(std, 4),
        "ci95_lower": round(lower, 4),
        "ci95_upper": round(upper, 4),
        "e1_baseline": e1_baseline,
        "mean_delta_vs_e1": round(center - e1_baseline, 4),
        "delta_vs_e1_ci95_lower": round(lower - e1_baseline, 4),
        "delta_vs_e1_ci95_upper": round(upper - e1_baseline, 4),
        "vs_E4_paired": {
            "mean_delta": round(delta_center, 4),
            "sample_std_delta": round(delta_std, 4),
            "delta_ci95_lower": round(delta_lower, 4),
            "delta_ci95_upper": round(delta_upper, 4),
        },
    }


def macro_recall(metrics: dict) -> float:
    return sum(
        float(metrics[direction][metric])
        for direction in DIRECTIONS
        for metric in ("R@1", "R@5", "R@10")
    ) / 6.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_delta(metrics: dict, reference: dict) -> dict:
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


def main() -> None:
    selection = read_json(RESULTS / "E5_selection.json")
    selected_weight = float(selection["selected"]["residual_weight"])
    results = {
        seed: {
            split: read_json(
                SEED_RESULTS / f"E5_seed{seed}_{split}_metrics.json"
            )
            for split in SPLITS
        }
        for seed in SEEDS
    }

    aggregates = {}
    macro = {}
    e1_macro_baseline = {"valid": 86.36, "test": 89.86}
    for split in SPLITS:
        baseline = results[SEEDS[0]][split]["baseline"]
        aggregates[split] = {}
        for direction in DIRECTIONS:
            aggregates[split][direction] = {}
            for metric in METRICS:
                values = [
                    float(
                        results[seed][split]["reranked"][direction][metric]
                    )
                    for seed in SEEDS
                ]
                pure_e4_values = [
                    float(
                        results[seed][split]["pure_e4"][direction][metric]
                    )
                    for seed in SEEDS
                ]
                aggregates[split][direction][metric] = aggregate(
                    values,
                    float(baseline[direction][metric]),
                    pure_e4_values,
                )
        e5_macro_values = [
            macro_recall(results[seed][split]["reranked"])
            for seed in SEEDS
        ]
        e4_macro_values = [
            macro_recall(results[seed][split]["pure_e4"])
            for seed in SEEDS
        ]
        macro[split] = aggregate(
            e5_macro_values,
            e1_macro_baseline[split],
            e4_macro_values,
        )

    checkpoint_records = selection["checkpoints"]
    multiseed = {
        "experiment": "E5-row-zscore-residual-fusion-multiseed",
        "project_root": str(PROJECT_ROOT),
        "seeds": list(SEEDS),
        "fusion": {
            "method": "per-query z-score residual fusion",
            "formula": "z(E4_reranker_logits) + weight * z(E1_top50_scores)",
            "residual_weight": selected_weight,
            "selection_split": "valid",
            "selection_metric": selection["selection_metric"],
            "validation_mean_macro_recall": selection["selected"][
                "mean_macro_recall"
            ],
            "validation_mean_delta_vs_pure_e4": selection[
                "mean_delta_vs_pure_e4"
            ],
        },
        "confidence_interval": {
            "method": "two-sided Student t interval over same-seed paired deltas",
            "confidence": 0.95,
            "degrees_of_freedom": 2,
            "t_critical": T_CRITICAL_95_DF2,
        },
        "checkpoints": checkpoint_records,
        "macro_mean_recall": macro,
        "aggregates": aggregates,
    }
    (RESULTS / "E5_multiseed_summary.json").write_text(
        json.dumps(multiseed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    main_result = results[42]
    main_summary = {
        "experiment": "E5-row-zscore-residual-fusion",
        "project_root": str(PROJECT_ROOT),
        "selected_seed": 42,
        "residual_weight": selected_weight,
        "formula": "z(E4_reranker_logits) + weight * z(E1_top50_scores)",
        "validation_selection": selection["selected"],
        "valid": {
            "baseline_E1": main_result["valid"]["baseline"],
            "pure_e4": main_result["valid"]["pure_e4"],
            "reranked": main_result["valid"]["reranked"],
            "delta_vs_E1": main_result["valid"]["delta_vs_E1"],
            "delta_vs_E4": main_result["valid"]["delta_vs_E4"],
            "top50_recall": main_result["valid"]["top50_recall"],
        },
        "test": {
            "baseline_E1": main_result["test"]["baseline"],
            "pure_e4": main_result["test"]["pure_e4"],
            "reranked": main_result["test"]["reranked"],
            "delta_vs_E1": main_result["test"]["delta_vs_E1"],
            "delta_vs_E4": main_result["test"]["delta_vs_E4"],
            "top50_recall": main_result["test"]["top50_recall"],
        },
        "resources": {
            "bundle_seconds": {
                str(seed): {
                    split: results[seed][split]["bundle_seconds"]
                    for split in SPLITS
                }
                for seed in SEEDS
            },
            "peak_allocated_mib": max(
                results[seed][split]["peak_allocated_mib"]
                for seed in SEEDS
                for split in SPLITS
            ),
            "peak_reserved_mib": max(
                results[seed][split]["peak_reserved_mib"]
                for seed in SEEDS
                for split in SPLITS
            ),
        },
        "checkpoints": checkpoint_records,
        "multiseed_summary": "results/data/E5_multiseed_summary.json",
    }
    (RESULTS / "E5_summary.json").write_text(
        json.dumps(main_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    FUSION_ARTIFACT.mkdir(parents=True, exist_ok=True)
    artifact = {
        "experiment": "E5-row-zscore-residual-fusion",
        "residual_weight": selected_weight,
        "formula": "z(E4_reranker_logits) + weight * z(E1_top50_scores)",
        "normalization": "per-query z-score independently over each Top-50 list",
        "selection_split": "valid",
        "selection_metric": selection["selection_metric"],
        "validation": {
            "pure_e4_mean_macro_recall": 88.1456,
            "fused_mean_macro_recall": selection["selected"][
                "mean_macro_recall"
            ],
            "mean_delta_vs_pure_e4": selection["mean_delta_vs_pure_e4"],
        },
        "checkpoints": checkpoint_records,
        "single_seed_summary": "results/data/E5_summary.json",
        "multiseed_summary": "results/data/E5_multiseed_summary.json",
    }
    (FUSION_ARTIFACT / "config.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "residual_weight": selected_weight,
                "test_macro": macro["test"],
                "summary": str(RESULTS / "E5_summary.json"),
                "multiseed": str(RESULTS / "E5_multiseed_summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
