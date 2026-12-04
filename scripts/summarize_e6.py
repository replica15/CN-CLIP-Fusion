from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "docs" / "results"
ARTIFACT = PROJECT_ROOT / "artifacts" / "fusion" / "e6_attributes"
SEEDS = ("42", "43", "44")
DIRECTIONS = ("text_to_image", "image_to_text")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def direction_score(metrics: dict, direction: str) -> float:
    return (
        float(metrics[direction]["R@1"])
        + float(metrics[direction]["R@5"])
        + float(metrics[direction]["R@10"])
    ) / 3.0


def main() -> None:
    selection = json.loads(
        (RESULTS / "E6_selection.json").read_text(encoding="utf-8")
    )
    candidates = selection["candidates"]
    pure_e5 = next(c for c in candidates if c["attribute_weight"] == 0.0)
    curve = []
    for candidate in candidates:
        direction_means = {}
        for direction in DIRECTIONS:
            values = [
                direction_score(candidate["seeds"][seed]["metrics"], direction)
                for seed in SEEDS
            ]
            direction_means[direction] = round(mean(values), 4)
        curve.append(
            {
                "attribute_weight": candidate["attribute_weight"],
                "mean_macro_recall": candidate["mean_macro_recall"],
                "direction_scores": direction_means,
                "macro_delta_vs_pure_e5": round(
                    float(candidate["mean_macro_recall"])
                    - float(pure_e5["mean_macro_recall"]),
                    4,
                ),
            }
        )

    nonzero = [row for row in curve if row["attribute_weight"] > 0]
    best_nonzero = max(
        nonzero,
        key=lambda row: (row["mean_macro_recall"], -row["attribute_weight"]),
    )
    low_weight = next(row for row in curve if row["attribute_weight"] == 0.05)
    seed_macro_deltas = {
        seed: round(
            float(
                next(
                    c
                    for c in candidates
                    if c["attribute_weight"] == 0.05
                )["seeds"][seed]["macro_recall"]
            )
            - float(pure_e5["seeds"][seed]["macro_recall"]),
            4,
        )
        for seed in SEEDS
    }

    summary = {
        "experiment": "E6-structured-attribute-fusion",
        "status": "rejected",
        "selection_split": "valid",
        "test_evaluated": False,
        "test_not_evaluated_reason": (
            "The valid-only selection chose beta=0, so E6 reduces exactly to E5."
        ),
        "attribute_method": {
            "source": "each caption independently",
            "categories": [
                "color",
                "scene",
                "person",
                "animal",
                "object",
                "action",
                "pattern",
                "quantity",
            ],
            "encoder": "E1 text LoRA",
            "lexicon_version": "handcrafted-v1",
            "fallback": "original caption when no category matches",
        },
        "attribute_coverage": selection["attribute_coverage"],
        "selection_metric": selection["selection_metric"],
        "selected_attribute_weight": selection["selected"]["attribute_weight"],
        "pure_e5_mean_macro_recall": pure_e5["mean_macro_recall"],
        "best_nonzero_weight": best_nonzero,
        "lowest_nonzero_probe": low_weight,
        "low_weight_seed_macro_deltas": seed_macro_deltas,
        "curve": curve,
        "decision": (
            "Keep E5 as the main method. Structured attribute residuals are "
            "rejected because every nonzero global weight fails to improve "
            "three-seed validation macro recall."
        ),
    }
    (RESULTS / "E6_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    ARTIFACT.mkdir(parents=True, exist_ok=True)
    artifact = {
        "experiment": "E6-structured-attribute-fusion",
        "status": "rejected",
        "selected_attribute_weight": 0.0,
        "base_method": "E5 residual fusion with lambda=0.20",
        "attribute_lexicon_version": "handcrafted-v1",
        "attribute_coverage_percent": mean(
            [float(value) for value in selection["attribute_coverage"].values()]
        ),
        "valid_pure_e5_macro_recall": pure_e5["mean_macro_recall"],
        "best_nonzero_weight": best_nonzero["attribute_weight"],
        "best_nonzero_macro_recall": best_nonzero["mean_macro_recall"],
        "test_evaluated": False,
        "selection": "docs/results/E6_selection.json",
        "summary": "docs/results/E6_summary.json",
        "decision": "Do not adopt E6; keep E5 as current main method.",
    }
    (ARTIFACT / "config.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
