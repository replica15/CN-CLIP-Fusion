from __future__ import annotations

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "data"
SEED_RESULTS = RESULTS / "seeds"
SEEDS = (42, 43, 44)
SPLITS = ("valid", "test")
DIRECTIONS = ("text_to_image", "image_to_text")
METRICS = ("R@1", "R@5", "R@10", "MRR")
T_CRITICAL_95_DF2 = 4.302652729696142


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def aggregate_metric(values: list[float], baseline: float) -> dict:
    center = mean(values)
    std = sample_std(values)
    half_width = T_CRITICAL_95_DF2 * std / math.sqrt(len(values))
    return {
        "values": [round(value, 4) for value in values],
        "mean": round(center, 4),
        "sample_std": round(std, 4),
        "ci95_lower": round(center - half_width, 4),
        "ci95_upper": round(center + half_width, 4),
        "e1_baseline": baseline,
        "mean_delta_vs_e1": round(center - baseline, 4),
        "delta_ci95_lower": round(center - half_width - baseline, 4),
        "delta_ci95_upper": round(center + half_width - baseline, 4),
    }


def main() -> None:
    seed_results = {}
    training = {}
    for seed in SEEDS:
        seed_results[seed] = {}
        for split in SPLITS:
            path = SEED_RESULTS / f"E3_seed{seed}_{split}.json"
            seed_results[seed][split] = json.loads(path.read_text(encoding="utf-8"))

    run_dirs = {
        42: PROJECT_ROOT / "experiments" / "E3" / "tau_010_long",
        43: PROJECT_ROOT / "experiments" / "E3" / "seed_43",
        44: PROJECT_ROOT / "experiments" / "E3" / "seed_44",
    }
    for seed, run_dir in run_dirs.items():
        summary = json.loads(
            (run_dir / "summary.json").read_text(encoding="utf-8")
        )
        training[str(seed)] = {
            "steps": summary["steps"],
            "training_seconds": summary["training_seconds"],
            "peak_allocated_mib": summary["peak_allocated_mib"],
            "peak_reserved_mib": summary["peak_reserved_mib"],
            "seed": summary["config"]["seed"],
        }

    aggregates = {}
    macro_recall = {}
    baseline_macro = {"valid": 86.36, "test": 89.86}
    for split in SPLITS:
        baseline = seed_results[SEEDS[0]][split]["baseline"]
        aggregates[split] = {}
        for direction in DIRECTIONS:
            aggregates[split][direction] = {}
            for metric in METRICS:
                values = [
                    float(seed_results[seed][split]["reranked"][direction][metric])
                    for seed in SEEDS
                ]
                aggregates[split][direction][metric] = aggregate_metric(
                    values, float(baseline[direction][metric])
                )
        macro_values = []
        for seed in SEEDS:
            metrics = seed_results[seed][split]["reranked"]
            macro_values.append(
                sum(
                    float(metrics[direction][metric])
                    for direction in DIRECTIONS
                    for metric in ("R@1", "R@5", "R@10")
                )
                / 6.0
            )
        macro_recall[split] = aggregate_metric(
            macro_values, baseline_macro[split]
        )

    output = {
        "experiment": "E3-multiseed",
        "project_root": str(PROJECT_ROOT),
        "seeds": list(SEEDS),
        "fixed_configuration": {
            "temperature": 0.10,
            "epochs": 20,
            "batch_groups": 1024,
            "learning_rate": 0.001,
        },
        "confidence_interval": {
            "method": "two-sided Student t interval over seeds",
            "confidence": 0.95,
            "degrees_of_freedom": 2,
            "t_critical": T_CRITICAL_95_DF2,
        },
        "training": training,
        "macro_mean_recall": macro_recall,
        "aggregates": aggregates,
    }
    destination = RESULTS / "E3_multiseed_summary.json"
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
