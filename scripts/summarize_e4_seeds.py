from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "docs" / "results"
SEED_RESULTS = RESULTS / "seeds"
SEEDS = (42, 43, 44)
SPLITS = ("valid", "test")
DIRECTIONS = ("text_to_image", "image_to_text")
METRICS = ("R@1", "R@5", "R@10", "MRR")
T_CRITICAL_95_DF2 = 4.302652729696142
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "rerankers" / "e4_hard_negatives"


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
    comparison_values: list[float],
) -> dict:
    center, std, lower, upper = interval(values)
    deltas = [
        value - reference
        for value, reference in zip(values, comparison_values)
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
        "delta_vs_e1_ci95_lower": round([lower, upper][0] - e1_baseline, 4),
        "delta_vs_e1_ci95_upper": round([lower, upper][1] - e1_baseline, 4),
        "vs_E3_paired": {
            "mean_delta": round(delta_center, 4),
            "sample_std_delta": round(delta_std, 4),
            "delta_ci95_lower": round(delta_lower, 4),
            "delta_ci95_upper": round(delta_upper, 4),
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def macro_recall(metrics: dict) -> float:
    return sum(
        float(metrics[direction][metric])
        for direction in DIRECTIONS
        for metric in ("R@1", "R@5", "R@10")
    ) / 6.0


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_result_path(seed: int, split: str) -> Path:
    candidates = (
        SEED_RESULTS / f"E4_seed{seed}_{split}.json",
        SEED_RESULTS / f"E4_seed{seed}_{split}_metrics.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing E4 seed {seed} {split} result; tried: "
        + ", ".join(str(path) for path in candidates)
    )


def main() -> None:
    e4_results = {
        seed: {
            split: read_json(seed_result_path(seed, split))
            for split in SPLITS
        }
        for seed in SEEDS
    }
    e3_results = {
        seed: {
            split: read_json(
                SEED_RESULTS / f"E3_seed{seed}_{split}.json"
            )
            for split in SPLITS
        }
        for seed in SEEDS
    }
    selections = {
        seed: read_json(
            SEED_RESULTS / f"E4_seed{seed}_selection.json"
        )
        for seed in SEEDS
    }
    run_dirs = {
        seed: PROJECT_ROOT / "experiments" / "E4" / f"seed_{seed}"
        for seed in SEEDS
    }

    training = {}
    selected_checkpoints = {}
    for seed, run_dir in run_dirs.items():
        summary = read_json(run_dir / "summary.json")
        selected = selections[seed]["selected"]
        training[str(seed)] = {
            "steps": summary["steps"],
            "training_seconds": summary["training_seconds"],
            "peak_allocated_mib": summary["peak_allocated_mib"],
            "peak_reserved_mib": summary["peak_reserved_mib"],
            "seed": summary["config"]["seed"],
        }
        selected_checkpoints[str(seed)] = {
            "path": selected["checkpoint"],
            "valid_macro_recall": selected["mean_recall"],
        }

    aggregates = {}
    macro = {}
    e1_macro_baseline = {"valid": 86.36, "test": 89.86}
    for split in SPLITS:
        e1_baseline = e4_results[SEEDS[0]][split]["baseline"]
        aggregates[split] = {}
        for direction in DIRECTIONS:
            aggregates[split][direction] = {}
            for metric in METRICS:
                values = [
                    float(
                        e4_results[seed][split]["reranked"][direction][metric]
                    )
                    for seed in SEEDS
                ]
                comparison_values = [
                    float(
                        e3_results[seed][split]["reranked"][direction][metric]
                    )
                    for seed in SEEDS
                ]
                aggregates[split][direction][metric] = aggregate(
                    values,
                    float(e1_baseline[direction][metric]),
                    comparison_values,
                )

        e4_macro_values = [
            macro_recall(e4_results[seed][split]["reranked"])
            for seed in SEEDS
        ]
        e3_macro_values = [
            macro_recall(e3_results[seed][split]["reranked"])
            for seed in SEEDS
        ]
        macro[split] = aggregate(
            e4_macro_values,
            e1_macro_baseline[split],
            e3_macro_values,
        )

    summary = {
        "experiment": "E4-rank-biased-hard-negatives-multiseed",
        "project_root": str(PROJECT_ROOT),
        "seeds": list(SEEDS),
        "fixed_configuration": {
            "initialization": "E3 seed-42 final checkpoint",
            "temperature": 0.10,
            "hard_negative_count": 16,
            "random_negative_count": 8,
            "candidate_depth": 50,
            "batch_groups": 1024,
            "epochs": 10,
            "learning_rate": 0.0002,
            "warmup_steps": 50,
        },
        "confidence_interval": {
            "method": "two-sided Student t interval over same-seed paired deltas",
            "confidence": 0.95,
            "degrees_of_freedom": 2,
            "t_critical": T_CRITICAL_95_DF2,
        },
        "training": training,
        "selected_checkpoints": selected_checkpoints,
        "macro_mean_recall": macro,
        "aggregates": aggregates,
    }
    (RESULTS / "E4_multiseed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    main_result = e4_results[42]
    e3_main = e3_results[42]
    e2_test = read_json(RESULTS / "E2_test_metrics.json")["reranked"]
    e2_valid = read_json(RESULTS / "E2_valid_metrics.json")["reranked"]
    final_checkpoint = ARTIFACT_ROOT / "final.pt"
    packaged_checkpoints = {
        "seed_42": final_checkpoint,
        "seed_43": ARTIFACT_ROOT / "seed_43.pt",
        "seed_44": ARTIFACT_ROOT / "seed_44.pt",
    }
    checkpoint_records = {
        f"seed_{seed}": {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for seed, path in zip(SEEDS, packaged_checkpoints.values())
    }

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

    seed_42_summary = {
        "experiment": "E4-rank-biased-hard-negatives",
        "project_root": str(PROJECT_ROOT),
        "selected_run": "experiments/E4/seed_42",
        "selected_checkpoint": selections[42]["selected"]["checkpoint"],
        "packaged_checkpoint": str(final_checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": checkpoint_records["seed_42"]["sha256"],
        "objective": {
            "retained_positives": "all",
            "hard_negatives_per_group": 16,
            "uniform_control_negatives_per_group": 8,
            "loss": "listwise softmax on the sampled candidate subset",
            "selection": "detached current-model scores; no selection gradient",
        },
        "training": read_json(
            PROJECT_ROOT / "experiments" / "E4" / "seed_42" / "summary.json"
        ),
        "selection": {
            "split": "valid",
            "metric": selections[42]["selection_metric"],
            "mean_recall": selections[42]["selected"]["mean_recall"],
            "mean_delta_vs_E3": selections[42]["selected"]["mean_delta_vs_E3"],
        },
        "valid": {
            "top50_recall": main_result["valid"]["top50_recall"],
            "baseline_E1": main_result["valid"]["baseline"],
            "reranked": main_result["valid"]["reranked"],
            "delta_vs_E1": main_result["valid"]["delta_vs_E1"],
            "delta_vs_E2": metric_delta(
                main_result["valid"]["reranked"],
                e2_valid,
            ),
            "delta_vs_E3": metric_delta(
                main_result["valid"]["reranked"],
                e3_main["valid"]["reranked"],
            ),
        },
        "test": {
            "top50_recall": main_result["test"]["top50_recall"],
            "baseline_E1": main_result["test"]["baseline"],
            "reranked": main_result["test"]["reranked"],
            "delta_vs_E1": main_result["test"]["delta_vs_E1"],
            "delta_vs_E2": metric_delta(
                main_result["test"]["reranked"],
                e2_test,
            ),
            "delta_vs_E3": metric_delta(
                main_result["test"]["reranked"],
                e3_main["test"]["reranked"],
            ),
        },
        "checkpoints": checkpoint_records,
        "multiseed_summary": "docs/results/E4_multiseed_summary.json",
        "conclusion": (
            "Rank-biased hard-negative sampling improves the tracked retrieval "
            "metrics over E3 on the seed-42 test run; the multiseed report "
            "records paired uncertainty."
        ),
    }
    (RESULTS / "E4_summary.json").write_text(
        json.dumps(seed_42_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "summary": str(RESULTS / "E4_summary.json"),
                "multiseed": str(RESULTS / "E4_multiseed_summary.json"),
                "test_macro": summary["macro_mean_recall"]["test"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
