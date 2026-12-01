from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .e2 import (
    CandidateData,
    GatedPairReranker,
    evaluate_reranker_split,
    load_candidates,
    pair_features,
)
from .paths import PROJECT_ROOT


E3_ROOT = PROJECT_ROOT / "experiments" / "E3"
E3_RESULTS_ROOT = PROJECT_ROOT / "docs" / "results"


def listwise_softmax_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    scaled = logits / temperature
    positive = scaled.masked_fill(~positive_mask, -float("inf"))
    positive_logsumexp = torch.logsumexp(positive, dim=1)
    all_logsumexp = torch.logsumexp(scaled, dim=1)
    return (all_logsumexp - positive_logsumexp).mean()


def _group_logits(
    model: GatedPairReranker,
    candidates: CandidateData,
    group_indices: np.ndarray,
) -> torch.Tensor:
    indices = candidates.indices[group_indices]
    query_features = torch.from_numpy(
        candidates.query_features[group_indices].astype(np.float32)
    ).to(next(model.parameters()).device)
    candidate_features = torch.from_numpy(
        candidates.candidate_features[indices].astype(np.float32)
    ).to(next(model.parameters()).device)
    group_count, candidate_count = indices.shape
    if candidates.direction == "i2t":
        image_side = query_features[:, None, :].expand(-1, candidate_count, -1)
        text_side = candidate_features
    else:
        image_side = candidate_features
        text_side = query_features[:, None, :].expand(-1, candidate_count, -1)
    features = pair_features(
        image_side.reshape(-1, image_side.shape[-1]),
        text_side.reshape(-1, text_side.shape[-1]),
    )
    return model(features).reshape(group_count, candidate_count)


def _positive_group_indices(candidates: CandidateData) -> np.ndarray:
    return np.flatnonzero(candidates.positive_mask.any(axis=1))


def _build_epoch_tasks(
    valid_groups: Dict[str, np.ndarray],
    batch_groups: int,
    rng: np.random.Generator,
) -> List[Tuple[str, np.ndarray]]:
    tasks: List[Tuple[str, np.ndarray]] = []
    for direction, group_indices in valid_groups.items():
        shuffled = rng.permutation(group_indices)
        for start in range(0, len(shuffled), batch_groups):
            tasks.append((direction, shuffled[start : start + batch_groups]))
    order = rng.permutation(len(tasks))
    return [tasks[index] for index in order]


def train_listwise(
    output_dir: Path,
    temperature: float = 0.07,
    batch_groups: int = 256,
    max_epochs: int = 5,
    max_steps: int = 0,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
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
    valid_groups = {
        direction: _positive_group_indices(data)
        for direction, data in candidates.items()
    }
    if any(len(values) == 0 for values in valid_groups.values()):
        raise RuntimeError("A listwise training direction has no positive candidates")

    model = GatedPairReranker(
        input_dim=2048, hidden_dim=hidden_dim, dropout=dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = sum(
        math.ceil(len(values) / batch_groups) for values in valid_groups.values()
    )
    planned_steps = max_epochs * steps_per_epoch
    if max_steps > 0:
        planned_steps = min(planned_steps, max_steps)

    def learning_rate_scale(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    log_path.write_text("", encoding="utf-8")
    config = {
        "temperature": temperature,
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
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "positive_groups": {
            direction: int(len(indices))
            for direction, indices in valid_groups.items()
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
    logged_steps = 0
    training_start = time.perf_counter()

    for epoch in range(max_epochs):
        tasks = _build_epoch_tasks(valid_groups, batch_groups, rng)
        for direction, group_indices in tasks:
            if max_steps > 0 and global_step >= max_steps:
                break
            logits = _group_logits(model, candidates[direction], group_indices)
            positive_mask = torch.from_numpy(
                candidates[direction].positive_mask[group_indices]
            ).to(device)
            loss = listwise_softmax_loss(logits, positive_mask, temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach())
            logged_steps += 1
            global_step += 1

            if global_step % log_interval == 0 or global_step == planned_steps:
                elapsed = time.perf_counter() - training_start
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "direction": direction,
                    "loss": round(running_loss / max(1, logged_steps), 6),
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": round(elapsed, 3),
                    "steps_per_second": round(global_step / max(elapsed, 1e-9), 3),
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
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)
                running_loss = 0.0
                logged_steps = 0

            if global_step % save_interval == 0:
                checkpoint = output_dir / "checkpoints" / f"step_{global_step:06d}.pt"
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


def evaluate_e3_split(
    split: str,
    checkpoint: Path,
    batch_rows: int = 8192,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    destination = output_path or E3_RESULTS_ROOT / f"E3_{split}_metrics.json"
    return evaluate_reranker_split(
        split=split,
        checkpoint=checkpoint,
        batch_rows=batch_rows,
        output_path=destination,
        experiment_name="E3-top50-listwise",
    )


def select_e3_checkpoint(
    run_directories: List[Path],
    batch_rows: int = 8192,
) -> Dict[str, Any]:
    candidates = []
    for run_directory in run_directories:
        checkpoint_dir = run_directory / "checkpoints"
        checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
        final_checkpoint = checkpoint_dir / "final.pt"
        if final_checkpoint.is_file():
            checkpoints.append(final_checkpoint)
        for checkpoint in checkpoints:
            result_path = (
                E3_RESULTS_ROOT
                / "checkpoints"
                / f"E3_valid_{run_directory.name}_{checkpoint.stem}.json"
            )
            result = evaluate_e3_split(
                "valid",
                checkpoint,
                batch_rows=batch_rows,
                output_path=result_path,
            )
            mean_recall = sum(
                result["reranked"][direction][metric]
                for direction in ("text_to_image", "image_to_text")
                for metric in ("R@1", "R@5", "R@10")
            ) / 6.0
            config = json.loads(
                (run_directory / "config.json").read_text(encoding="utf-8")
            )
            candidates.append(
                {
                    "run": str(run_directory),
                    "temperature": config["temperature"],
                    "checkpoint": str(checkpoint),
                    "mean_recall": round(mean_recall, 4),
                    "metrics": result["reranked"],
                    "delta_vs_E1": result["delta_vs_E1"],
                    "top50_recall": result["top50_recall"],
                    "result_path": str(result_path),
                }
            )
    if not candidates:
        raise FileNotFoundError("No E3 checkpoints found")
    candidates.sort(key=lambda item: item["mean_recall"], reverse=True)
    summary = {
        "selection_split": "valid",
        "selection_metric": "mean of text-to-image and image-to-text R@1/R@5/R@10",
        "selected": candidates[0],
        "candidates": candidates,
    }
    destination = E3_RESULTS_ROOT / "E3_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
