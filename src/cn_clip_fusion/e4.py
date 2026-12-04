from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from .e2 import (
    GatedPairReranker,
    evaluate_reranker_split,
    load_candidates,
)
from .e3 import (
    _build_epoch_tasks,
    _group_logits,
    _positive_group_indices,
    listwise_softmax_loss,
)
from .paths import PROJECT_ROOT


E4_ROOT = PROJECT_ROOT / "experiments" / "E4"
E4_RESULTS_ROOT = PROJECT_ROOT / "docs" / "results"
E3_INIT_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "rerankers" / "e3_listwise" / "final.pt"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_biased_hard_negative_mask(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    hard_negative_count: int = 16,
    random_negative_count: int = 8,
) -> torch.Tensor:
    """Select negatives by current score plus uniform controls.

    Every positive candidate remains selected. The selected candidates form the
    listwise training list for this optimization step. Selection uses detached
    logits, so the ranking bias itself does not create a gradient path.
    """

    if logits.ndim != 2 or positive_mask.shape != logits.shape:
        raise ValueError("logits and positive_mask must have the same 2-D shape")
    if positive_mask.dtype != torch.bool:
        raise TypeError("positive_mask must be boolean")
    if hard_negative_count < 0 or random_negative_count < 0:
        raise ValueError("negative counts must be non-negative")
    if not bool(positive_mask.any(dim=1).all()):
        raise ValueError("each group must contain at least one positive")
    if logits.shape[1] < 2:
        raise ValueError("each group must contain at least one negative")

    negative_mask = ~positive_mask
    minimum_negatives = int(negative_mask.sum(dim=1).min().item())
    hard_count = min(hard_negative_count, minimum_negatives)
    random_count = min(
        random_negative_count,
        max(0, minimum_negatives - hard_count),
    )

    hard_mask = torch.zeros_like(positive_mask)
    if hard_count:
        hard_scores = logits.detach().masked_fill(~negative_mask, -torch.inf)
        _, hard_indices = torch.topk(hard_scores, k=hard_count, dim=1)
        hard_mask.scatter_(1, hard_indices, True)

    random_mask = torch.zeros_like(positive_mask)
    if random_count:
        remaining = negative_mask & ~hard_mask
        random_priorities = torch.rand(
            logits.shape,
            dtype=torch.float32,
            device=logits.device,
        ).masked_fill(~remaining, -torch.inf)
        _, random_indices = torch.topk(
            random_priorities,
            k=random_count,
            dim=1,
        )
        random_mask.scatter_(1, random_indices, True)

    return positive_mask | hard_mask | random_mask


def hard_negative_sampled_listwise_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    temperature: float,
    hard_negative_count: int = 16,
    random_negative_count: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    selected_mask = rank_biased_hard_negative_mask(
        logits=logits,
        positive_mask=positive_mask,
        hard_negative_count=hard_negative_count,
        random_negative_count=random_negative_count,
    )
    selected_logits = logits.masked_fill(~selected_mask, -torch.inf)
    loss = listwise_softmax_loss(
        selected_logits,
        positive_mask,
        temperature=temperature,
    )
    return loss, selected_mask


def train_e4(
    output_dir: Path,
    init_checkpoint: Path = E3_INIT_CHECKPOINT,
    temperature: float = 0.10,
    hard_negative_count: int = 16,
    random_negative_count: int = 8,
    batch_groups: int = 1024,
    max_epochs: int = 10,
    max_steps: int = 0,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    hidden_dim: int = 512,
    dropout: float = 0.1,
    seed: int = 42,
    log_interval: int = 20,
    save_interval: int = 100,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    candidates = {
        "i2t": load_candidates("train", "i2t"),
        "t2i": load_candidates("train", "t2i"),
    }
    positive_groups = {
        direction: _positive_group_indices(data)
        for direction, data in candidates.items()
    }
    if any(len(indices) == 0 for indices in positive_groups.values()):
        raise RuntimeError("A training direction has no positive candidate groups")

    model = GatedPairReranker(
        input_dim=2048,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    initialization = torch.load(init_checkpoint, map_location="cpu")
    model.load_state_dict(initialization["state_dict"])
    del initialization

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    steps_per_epoch = sum(
        math.ceil(len(indices) / batch_groups)
        for indices in positive_groups.values()
    )
    planned_steps = max_epochs * steps_per_epoch
    if max_steps > 0:
        planned_steps = min(planned_steps, max_steps)

    def learning_rate_scale(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_scale,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    log_path.write_text("", encoding="utf-8")
    config = {
        "objective": "rank-biased hard-negative listwise softmax",
        "initialization": str(init_checkpoint),
        "initialization_sha256": _sha256_file(init_checkpoint),
        "temperature": temperature,
        "hard_negative_count": hard_negative_count,
        "random_negative_count": random_negative_count,
        "candidate_depth": 50,
        "batch_groups": batch_groups,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "planned_steps": planned_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "positive_groups": {
            direction: int(len(indices))
            for direction, indices in positive_groups.items()
        },
        "candidate_recall": {
            direction: float(data.recall_at_k)
            for direction, data in candidates.items()
        },
        "steps_per_epoch": steps_per_epoch,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    global_step = 0
    running_loss = 0.0
    running_selected = 0.0
    logged_steps = 0
    training_start = time.perf_counter()

    for epoch in range(max_epochs):
        tasks = _build_epoch_tasks(positive_groups, batch_groups, rng)
        for direction, group_indices in tasks:
            if max_steps > 0 and global_step >= max_steps:
                break
            logits = _group_logits(
                model,
                candidates[direction],
                group_indices,
            )
            positive_mask = torch.from_numpy(
                candidates[direction].positive_mask[group_indices]
            ).to(device)
            loss, selected_mask = hard_negative_sampled_listwise_loss(
                logits=logits,
                positive_mask=positive_mask,
                temperature=temperature,
                hard_negative_count=hard_negative_count,
                random_negative_count=random_negative_count,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            running_selected += float(selected_mask.float().sum(dim=1).mean())
            logged_steps += 1
            global_step += 1

            if global_step % log_interval == 0 or global_step == planned_steps:
                elapsed = time.perf_counter() - training_start
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "direction": direction,
                    "loss": round(running_loss / max(1, logged_steps), 6),
                    "mean_selected_candidates": round(
                        running_selected / max(1, logged_steps),
                        4,
                    ),
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": round(elapsed, 3),
                    "steps_per_second": round(
                        global_step / max(elapsed, 1e-9),
                        3,
                    ),
                    "peak_allocated_mib": (
                        round(
                            torch.cuda.max_memory_allocated(device) / (1024**2),
                            1,
                        )
                        if device.type == "cuda"
                        else 0.0
                    ),
                    "peak_reserved_mib": (
                        round(
                            torch.cuda.max_memory_reserved(device) / (1024**2),
                            1,
                        )
                        if device.type == "cuda"
                        else 0.0
                    ),
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)
                running_loss = 0.0
                running_selected = 0.0
                logged_steps = 0

            if global_step % save_interval == 0:
                checkpoint = (
                    output_dir / "checkpoints" / f"step_{global_step:06d}.pt"
                )
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "step": global_step,
                        "state_dict": model.state_dict(),
                        "config": config,
                    },
                    checkpoint,
                )
        if max_steps > 0 and global_step >= max_steps:
            break

    final_path = output_dir / "checkpoints" / "final.pt"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": global_step,
            "state_dict": model.state_dict(),
            "config": config,
        },
        final_path,
    )
    result = {
        "status": "complete",
        "steps": global_step,
        "training_seconds": round(time.perf_counter() - training_start, 3),
        "peak_allocated_mib": (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        ),
        "peak_reserved_mib": (
            round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        ),
        "checkpoint": str(final_path),
        "log": str(log_path),
        "config": config,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def evaluate_e4_split(
    split: str,
    checkpoint: Path,
    batch_rows: int = 8192,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    destination = output_path or E4_RESULTS_ROOT / f"E4_{split}_metrics.json"
    return evaluate_reranker_split(
        split=split,
        checkpoint=checkpoint,
        batch_rows=batch_rows,
        output_path=destination,
        experiment_name="E4-top50-rank-hard-negative",
    )


def _macro_recall(metrics: Dict[str, Any]) -> float:
    return sum(
        metrics[direction][metric]
        for direction in ("text_to_image", "image_to_text")
        for metric in ("R@1", "R@5", "R@10")
    ) / 6.0


def _metric_delta(
    metrics: Dict[str, Any],
    reference: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    return {
        direction: {
            metric: round(
                float(metrics[direction][metric])
                - float(reference[direction][metric]),
                4,
            )
            for metric in ("R@1", "R@5", "R@10", "MRR")
        }
        for direction in ("text_to_image", "image_to_text")
    }


def select_e4_checkpoint(
    run_directories: List[Path],
    batch_rows: int = 8192,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    e3_valid_path = E4_RESULTS_ROOT / "E3_valid_metrics.json"
    e3_metrics = None
    if e3_valid_path.is_file():
        e3_metrics = json.loads(
            e3_valid_path.read_text(encoding="utf-8")
        )["reranked"]

    candidates = []
    for run_directory in run_directories:
        checkpoint_dir = run_directory / "checkpoints"
        checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
        final_checkpoint = checkpoint_dir / "final.pt"
        if final_checkpoint.is_file():
            checkpoints.append(final_checkpoint)
        for checkpoint in checkpoints:
            result_path = (
                E4_RESULTS_ROOT
                / "checkpoints"
                / f"E4_valid_{run_directory.name}_{checkpoint.stem}.json"
            )
            result = evaluate_e4_split(
                "valid",
                checkpoint,
                batch_rows=batch_rows,
                output_path=result_path,
            )
            mean_recall = _macro_recall(result["reranked"])
            candidate = {
                "run": str(run_directory),
                "checkpoint": str(checkpoint),
                "mean_recall": round(mean_recall, 4),
                "metrics": result["reranked"],
                "delta_vs_E1": result["delta_vs_E1"],
                "top50_recall": result["top50_recall"],
                "result_path": str(result_path),
            }
            if e3_metrics is not None:
                candidate["delta_vs_E3"] = _metric_delta(
                    result["reranked"],
                    e3_metrics,
                )
                candidate["mean_delta_vs_E3"] = round(
                    mean_recall - _macro_recall(e3_metrics),
                    4,
                )
            candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError("No E4 checkpoints found")
    candidates.sort(key=lambda item: item["mean_recall"], reverse=True)
    summary = {
        "selection_split": "valid",
        "selection_metric": "mean of text-to-image and image-to-text R@1/R@5/R@10",
        "selected": candidates[0],
        "candidates": candidates,
    }
    destination = output_path or E4_RESULTS_ROOT / "E4_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
