from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "data"
DESTINATION = RESULTS / "CLOSEOUT_validation.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def markdown_files() -> list[Path]:
    output = []
    for path in PROJECT_ROOT.rglob("*.md"):
        relative_parts = set(path.relative_to(PROJECT_ROOT).parts)
        if relative_parts.intersection({".git", ".venv", "vendor", "node_modules"}):
            continue
        output.append(path)
    return sorted(output)


def check_markdown_links() -> dict:
    missing = []
    checked = 0
    for path in markdown_files():
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1).strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            if re.match(r"^(https?:|#|mailto:|codex:|file:)", target):
                continue
            target = re.split(r"[?#]", target, maxsplit=1)[0]
            if not target:
                continue
            checked += 1
            resolved = Path(target)
            if not resolved.is_absolute():
                resolved = path.parent / target
            if not resolved.exists():
                missing.append(
                    {
                        "file": relative(path),
                        "target": target,
                    }
                )
    return {
        "markdown_files": len(markdown_files()),
        "relative_links": checked,
        "missing": missing,
    }


def main() -> None:
    required = [
        "README.md",
        "paper/CN-CLIP-Fusion_Course_Paper.pdf",
        "paper/CN-CLIP-Fusion_Course_Paper.tex",
        "requirements.txt",
        "results/experiments_summary.csv",
        "results/metrics_comparison.png",
        "results/data/asset-manifest.json",
        "results/data/E4_multiseed_summary.json",
        "results/data/E5_multiseed_summary.json",
        "results/data/E5_refinement_analysis.json",
        "results/data/E5_error_analysis.json",
        "results/data/reference/E1_test_official_ranks.npz",
        "results/data/candidate_pool_audit.json",
        "results/data/E6_summary.json",
        "results/qualitative_cases/cases.json",
        "results/qualitative_cases/case_1_success_seed42.png",
        "results/qualitative_cases/case_2_failure_seed42.png",
        "artifacts/fusion/e5_residual/config.json",
        "artifacts/fusion/e6_attributes/config.json",
        "artifacts/rerankers/e4_hard_negatives/final.pt",
    ]
    missing_required = [
        value for value in required if not (PROJECT_ROOT / value).is_file()
    ]

    json_errors = []
    json_files = sorted(RESULTS.rglob("*.json"))
    for path in json_files:
        try:
            read_json(path)
        except Exception as error:
            json_errors.append({"path": relative(path), "error": str(error)})

    link_check = check_markdown_links()
    e5_summary = read_json(RESULTS / "E5_multiseed_summary.json")
    e1_test = read_json(RESULTS / "E1_test_metrics.json")
    e5_test = read_json(RESULTS / "seeds/E5_seed42_test_metrics.json")
    e5_error = read_json(RESULTS / "E5_error_analysis.json")
    candidate_pool = read_json(RESULTS / "candidate_pool_audit.json")
    qualitative_cases = read_json(
        PROJECT_ROOT / "results/qualitative_cases/cases.json"
    )
    e6_summary = read_json(RESULTS / "E6_summary.json")
    e5_config = read_json(PROJECT_ROOT / "artifacts/fusion/e5_residual/config.json")
    e6_config = read_json(PROJECT_ROOT / "artifacts/fusion/e6_attributes/config.json")

    artifact_paths = [
        PROJECT_ROOT / "artifacts/adapters/e1_text_lora/final.pt",
        PROJECT_ROOT / "artifacts/rerankers/e2_bce/final.pt",
        PROJECT_ROOT / "artifacts/rerankers/e3_listwise/final.pt",
        PROJECT_ROOT / "artifacts/rerankers/e3_listwise/seed_43.pt",
        PROJECT_ROOT / "artifacts/rerankers/e3_listwise/seed_44.pt",
        PROJECT_ROOT / "artifacts/rerankers/e4_hard_negatives/final.pt",
        PROJECT_ROOT / "artifacts/rerankers/e4_hard_negatives/seed_43.pt",
        PROJECT_ROOT / "artifacts/rerankers/e4_hard_negatives/seed_44.pt",
    ]
    artifacts = {
        relative(path): {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in artifact_paths
    }

    semantic_errors = []
    project_markdown = [
        relative(path)
        for path in markdown_files()
        if path.name != "README.md" or path.parent != PROJECT_ROOT
    ]
    if project_markdown:
        semantic_errors.append(
            "Unexpected project documentation: "
            + ", ".join(project_markdown)
        )
    if e5_config.get("residual_weight") != 0.2:
        semantic_errors.append("E5 primary residual weight is not 0.20")
    if e5_summary.get("macro_mean_recall", {}).get("test", {}).get("mean") != 90.9122:
        semantic_errors.append("E5 test macro recall does not match 90.9122")
    if e6_summary.get("selected_attribute_weight") != 0:
        semantic_errors.append("E6 selected weight is not zero")
    if e6_summary.get("test_evaluated") is not False:
        semantic_errors.append("E6 unexpectedly evaluated test")
    if e6_config.get("status") != "rejected":
        semantic_errors.append("E6 config status is not rejected")
    if (RESULTS / "E6_test_metrics.json").exists():
        semantic_errors.append("Unexpected E6 test metrics file exists")

    t2i_error = e5_error["directions"]["text_to_image"]["e1_to_e5"]
    t2i_net = t2i_error["top1_corrected"] - t2i_error["top1_regressed"]
    t2i_metric_delta = round(
        (
            e5_test["reranked"]["text_to_image"]["R@1"]
            - e1_test["metrics"]["text_to_image"]["R@1"]
        )
        * 50
    )
    if t2i_net != t2i_metric_delta:
        semantic_errors.append(
            "T2I Top-1 correction/regression net change does not match "
            "the E1/E5 R@1 metric delta"
        )
    e1_reference = e5_error["directions"]["text_to_image"]["e1_reference"]
    if (
        e1_reference["metrics"]["text_to_image"]
        != e1_test["metrics"]["text_to_image"]
    ):
        semantic_errors.append(
            "E5 error analysis does not use the official E1 metric reference"
        )

    train_t2i = candidate_pool["splits"]["train"]["t2i"]
    test_t2i = candidate_pool["splits"]["test"]["t2i"]
    train_i2t = candidate_pool["splits"]["train"]["i2t"]
    test_i2t = candidate_pool["splits"]["test"]["i2t"]
    if (
        train_t2i["candidate_pool_size"],
        test_t2i["candidate_pool_size"],
        train_i2t["candidate_pool_size"],
        test_i2t["candidate_pool_size"],
    ) != (29783, 1000, 148915, 5000):
        semantic_errors.append("Candidate pool direction audit is inconsistent")

    case_kinds = {
        case["kind"]: case for case in qualitative_cases.get("cases", [])
    }
    if set(case_kinds) != {"success", "failure"}:
        semantic_errors.append(
            "Qualitative case export must contain one success and one failure"
        )
    else:
        success = case_kinds["success"]
        failure = case_kinds["failure"]
        if not (success["e1_rank"] > 1 and success["e5_rank"] == 1):
            semantic_errors.append("Qualitative success case ranks are invalid")
        if not (failure["e1_rank"] == 1 and failure["e5_rank"] > 1):
            semantic_errors.append("Qualitative failure case ranks are invalid")

    checks = {
        "required_files": {
            "ok": not missing_required,
            "missing": missing_required,
        },
        "json_parse": {
            "ok": not json_errors,
            "files": len(json_files),
            "errors": json_errors,
        },
        "markdown_links": {
            "ok": not link_check["missing"],
            **link_check,
        },
        "semantics": {
            "ok": not semantic_errors,
            "errors": semantic_errors,
        },
    }
    output: dict[str, Any] = {
        "experiment": "CN-CLIP-Fusion-closeout-validation",
        "project_root": str(PROJECT_ROOT),
        "checks": checks,
        "overall_ok": all(check["ok"] for check in checks.values()),
        "primary_method": {
            "name": "E5 residual fusion",
            "residual_weight": 0.2,
            "test_t2i_R1": e5_summary["aggregates"]["test"][
                "text_to_image"
            ]["R@1"]["mean"],
            "test_i2t_R1": e5_summary["aggregates"]["test"][
                "image_to_text"
            ]["R@1"]["mean"],
            "test_macro_recall": e5_summary["macro_mean_recall"]["test"][
                "mean"
            ],
        },
        "rejected_method": {
            "name": "E6 structured attributes",
            "selected_weight": e6_summary["selected_attribute_weight"],
            "test_evaluated": e6_summary["test_evaluated"],
            "reason": e6_summary["test_not_evaluated_reason"],
        },
        "artifacts": artifacts,
        "key_result_files": {
            "E5 selection": "results/data/E5_selection.json",
            "E5 refinement": "results/data/E5_refinement_analysis.json",
            "E5 error analysis": "results/data/E5_error_analysis.json",
            "E1 official ranks": "results/data/reference/E1_test_official_ranks.npz",
            "Candidate pool audit": "results/data/candidate_pool_audit.json",
            "Qualitative retrieval cases": "results/qualitative_cases/cases.json",
            "E5 multiseed": "results/data/E5_multiseed_summary.json",
            "E6 selection": "results/data/E6_selection.json",
            "E6 negative summary": "results/data/E6_summary.json",
        },
    }
    DESTINATION.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
