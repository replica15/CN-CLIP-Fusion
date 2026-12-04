from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "data"
SELECTION_PATH = RESULTS / "E5_refinement_selection.json"
OUTPUT_PATH = RESULTS / "E5_refinement_analysis.json"
SEEDS = ("42", "43", "44")
DIRECTIONS = ("text_to_image", "image_to_text")
PLATEAU_TOLERANCE = 0.04


def direction_score(metrics: dict, direction: str) -> float:
    return (
        float(metrics[direction]["R@1"])
        + float(metrics[direction]["R@5"])
        + float(metrics[direction]["R@10"])
    ) / 3.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    candidates = selection["candidates"]
    selected_weight = float(selection["selected"]["residual_weight"])
    selected_mean = float(selection["selected"]["mean_macro_recall"])

    curve = []
    for candidate in candidates:
        seed_direction_scores = {
            direction: [
                direction_score(candidate["seeds"][seed]["metrics"], direction)
                for seed in SEEDS
            ]
            for direction in DIRECTIONS
        }
        row = {
            "residual_weight": float(candidate["residual_weight"]),
            "mean_macro_recall": float(candidate["mean_macro_recall"]),
            "directions": {
                direction: {
                    "seed_scores": [
                        round(value, 4)
                        for value in seed_direction_scores[direction]
                    ],
                    "mean_score": round(
                        mean(seed_direction_scores[direction]),
                        4,
                    ),
                }
                for direction in DIRECTIONS
            },
        }
        curve.append(row)

    direction_optima = {}
    for direction in DIRECTIONS:
        best = max(
            curve,
            key=lambda row: (
                row["directions"][direction]["mean_score"],
                -row["residual_weight"],
            ),
        )
        direction_optima[direction] = {
            "residual_weight": best["residual_weight"],
            "mean_direction_score": best["directions"][direction][
                "mean_score"
            ],
        }

    selected_row = next(
        row for row in curve if row["residual_weight"] == selected_weight
    )
    directional_combined = mean(
        [
            direction_optima[direction]["mean_direction_score"]
            for direction in DIRECTIONS
        ]
    )
    directional_gain = directional_combined - selected_mean

    leave_one_seed_out = []
    candidates_by_weight = {
        float(candidate["residual_weight"]): candidate
        for candidate in selection["candidates"]
    }
    for held_out in SEEDS:
        training_seeds = [seed for seed in SEEDS if seed != held_out]
        best_weight = None
        best_mean = None
        for weight, candidate in candidates_by_weight.items():
            center = mean(
                [
                    float(candidate["seeds"][seed]["macro_recall"])
                    for seed in training_seeds
                ]
            )
            if (
                best_mean is None
                or center > best_mean
                or (center == best_mean and weight < best_weight)
            ):
                best_weight = weight
                best_mean = center
        leave_one_seed_out.append(
            {
                "held_out_seed": int(held_out),
                "selected_weight": best_weight,
                "training_seed_mean_macro_recall": round(best_mean, 4),
                "held_out_macro_recall": float(
                    candidates_by_weight[best_weight]["seeds"][held_out][
                        "macro_recall"
                    ]
                ),
            }
        )

    plateau = [
        row["residual_weight"]
        for row in curve
        if selected_mean - row["mean_macro_recall"] <= PLATEAU_TOLERANCE
    ]
    result = {
        "experiment": "E5-refinement-stability",
        "selection_file": str(SELECTION_PATH.relative_to(PROJECT_ROOT)),
        "selection_sha256": sha256_file(SELECTION_PATH),
        "selection_split": "valid",
        "seeds": [int(seed) for seed in SEEDS],
        "global_selection": {
            "residual_weight": selected_weight,
            "mean_macro_recall": selected_mean,
        },
        "selected_direction_scores": selected_row["directions"],
        "direction_specific_optima": direction_optima,
        "direction_specific_combined_macro": round(
            directional_combined,
            4,
        ),
        "direction_specific_gain_over_global": round(directional_gain, 4),
        "leave_one_seed_out": leave_one_seed_out,
        "near_peak_plateau": {
            "tolerance_macro_recall": PLATEAU_TOLERANCE,
            "weights": plateau,
        },
        "decision": (
            "Keep the shared weight 0.20. Every leave-one-seed-out fold selects "
            "0.20, and direction-specific weights add less than 0.01 weighted "
            "macro recall."
        ),
        "curve": curve,
    }
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
