from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .e0 import _rank_summary, compute_metrics
from .e1 import (
    build_text_encoder,
    encode_texts,
    load_image_cache,
    load_lora_checkpoint,
)
from .paths import DATASET_ROOT, PROJECT_ROOT


E2_ROOT = PROJECT_ROOT / "experiments" / "E2"
E2_RESULTS_ROOT = PROJECT_ROOT / "results" / "data"
E1_ADAPTER = PROJECT_ROOT / "artifacts" / "adapters" / "e1_text_lora" / "final.pt"
TOPK = 50


@dataclass
class CandidateData:
    query_ids: np.ndarray
    candidate_ids: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    positive_mask: np.ndarray
    recall_at_k: float
    query_features: np.ndarray
    candidate_features: np.ndarray
    direction: str


class GatedPairReranker(nn.Module):
    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.gate = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.projection(features)) * torch.sigmoid(
            self.gate(features)
        )
        return self.output(self.dropout(hidden)).squeeze(-1)


def pair_features(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            image_features,
            text_features,
            image_features * text_features,
            torch.abs(image_features - text_features),
        ),
        dim=-1,
    )


def _load_text_records(split: str) -> List[Dict[str, Any]]:
    path = DATASET_ROOT / "processed" / f"{split}_texts.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def text_cache_path(split: str) -> Path:
    return E2_ROOT / f"{split}_e1_text_features.npz"


def candidate_cache_path(split: str, direction: str) -> Path:
    return E2_ROOT / "candidates" / f"{split}_{direction}_top50.npz"


def prepare_text_features(
    split: str,
    batch_size: int = 64,
    force: bool = False,
) -> Dict[str, Any]:
    destination = text_cache_path(split)
    if destination.is_file() and not force:
        with np.load(destination) as cached:
            return {
                "split": split,
                "status": "cached",
                "path": str(destination),
                "texts": int(len(cached["text_ids"])),
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    bundle = build_text_encoder(device=device)
    load_lora_checkpoint(bundle, E1_ADAPTER)
    bundle.model.eval()
    records = _load_text_records(split)
    text_ids = np.asarray([int(item["text_id"]) for item in records], dtype=np.int64)
    texts = [str(item["text"]) for item in records]
    features = encode_texts(
        bundle, texts, batch_size=batch_size, desc=f"{split} E1 text features"
    ).astype(np.float16)
    timing = {
        "total_seconds": round(time.perf_counter() - start, 3),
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        text_ids=text_ids,
        text_features=features,
        timing_json=np.asarray(json.dumps(timing)),
    )
    return {
        "split": split,
        "status": "created",
        "path": str(destination),
        "texts": int(len(text_ids)),
        "timing": timing,
    }


def load_text_features(split: str) -> Tuple[np.ndarray, np.ndarray, Path]:
    path = text_cache_path(split)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing E1 text feature cache for {split}: {path}. "
            "Run scripts/prepare_e2.py first."
        )
    with np.load(path) as cached:
        text_ids = cached["text_ids"].astype(np.int64)
        text_features = cached["text_features"].astype(np.float16)
    return text_ids, text_features, path


def _annotation_maps(split: str) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    text_to_image: Dict[int, int] = {}
    image_to_texts: Dict[int, List[int]] = {}
    for item in _load_text_records(split):
        text_id = int(item["text_id"])
        image_id = int(item["image_ids"][0])
        text_to_image[text_id] = image_id
        image_to_texts.setdefault(image_id, []).append(text_id)
    return text_to_image, image_to_texts


def build_candidates(
    split: str,
    direction: str,
    query_batch_size: int = 128,
    force: bool = False,
) -> Dict[str, Any]:
    if direction not in ("i2t", "t2i"):
        raise ValueError(f"Unsupported direction: {direction}")
    destination = candidate_cache_path(split, direction)
    if destination.is_file() and not force:
        with np.load(destination) as cached:
            return {
                "split": split,
                "direction": direction,
                "status": "cached",
                "path": str(destination),
                "recall_at_50": float(cached["recall_at_50"]),
            }

    image_ids, image_features, image_cache = load_image_cache(split)
    text_ids, text_features, text_cache = load_text_features(split)
    text_to_image, image_to_texts = _annotation_maps(split)

    if direction == "i2t":
        query_ids = image_ids
        query_features = image_features
        candidate_ids = text_ids
        candidate_features = text_features
        positives_by_query = image_to_texts
    else:
        query_ids = text_ids
        query_features = text_features
        candidate_ids = image_ids
        candidate_features = image_features
        positives_by_query = {
            text_id: [image_id] for text_id, image_id in text_to_image.items()
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidate_tensor = torch.from_numpy(
        candidate_features.astype(np.float32)
    ).to(device)
    all_indices: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    with torch.no_grad():
        for begin in tqdm(
            range(0, len(query_features), query_batch_size),
            desc=f"{split} {direction} candidates",
        ):
            end = min(begin + query_batch_size, len(query_features))
            query_tensor = torch.from_numpy(
                query_features[begin:end].astype(np.float32)
            ).to(device)
            scores = query_tensor @ candidate_tensor.t()
            values, indices = torch.topk(scores, k=min(TOPK, len(candidate_ids)), dim=1)
            values_np = values.cpu().numpy()
            indices_np = indices.cpu().numpy()
            masks = np.zeros(indices_np.shape, dtype=np.bool_)
            for row, query_id in enumerate(query_ids[begin:end].tolist()):
                positive_ids = positives_by_query[int(query_id)]
                selected_ids = candidate_ids[indices_np[row]].tolist()
                masks[row] = [
                    int(candidate_id) in positive_ids for candidate_id in selected_ids
                ]
            all_indices.append(indices_np.astype(np.int32))
            all_scores.append(values_np.astype(np.float16))
            all_masks.append(masks)

    indices_array = np.concatenate(all_indices, axis=0)
    scores_array = np.concatenate(all_scores, axis=0)
    mask_array = np.concatenate(all_masks, axis=0)
    recall = float(np.mean(mask_array.any(axis=1)) * 100.0)
    timing = {
        "seconds": round(time.perf_counter() - start, 3),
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        query_ids=query_ids,
        candidate_ids=candidate_ids,
        indices=indices_array,
        scores=scores_array,
        positive_mask=mask_array,
        recall_at_50=np.asarray(recall),
        timing_json=np.asarray(json.dumps(timing)),
        image_cache=np.asarray(str(image_cache)),
        text_cache=np.asarray(str(text_cache)),
    )
    return {
        "split": split,
        "direction": direction,
        "status": "created",
        "path": str(destination),
        "queries": int(len(query_ids)),
        "recall_at_50": recall,
        "timing": timing,
    }


def load_candidates(split: str, direction: str) -> CandidateData:
    path = candidate_cache_path(split, direction)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing candidate cache: {path}. Run scripts/prepare_e2.py."
        )
    with np.load(path) as cached:
        query_ids = cached["query_ids"].astype(np.int64)
        candidate_ids = cached["candidate_ids"].astype(np.int64)
        indices = cached["indices"].astype(np.int64)
        scores = cached["scores"].astype(np.float32)
        positive_mask = cached["positive_mask"].astype(np.bool_)
        recall_at_k = float(cached["recall_at_50"])

    image_ids, image_features, _ = load_image_cache(split)
    text_ids, text_features, _ = load_text_features(split)
    if direction == "i2t":
        query_features = image_features
        candidate_features = text_features
        if not np.array_equal(query_ids, image_ids):
            raise ValueError("Image query ids do not match image feature cache")
        if not np.array_equal(candidate_ids, text_ids):
            raise ValueError("Text candidate ids do not match text feature cache")
    else:
        query_features = text_features
        candidate_features = image_features
        if not np.array_equal(query_ids, text_ids):
            raise ValueError("Text query ids do not match text feature cache")
        if not np.array_equal(candidate_ids, image_ids):
            raise ValueError("Image candidate ids do not match image feature cache")
    return CandidateData(
        query_ids=query_ids,
        candidate_ids=candidate_ids,
        indices=indices,
        scores=scores,
        positive_mask=positive_mask,
        recall_at_k=recall_at_k,
        query_features=query_features,
        candidate_features=candidate_features,
        direction=direction,
    )


def _sample_training_candidates(
    candidates: CandidateData,
    batch_indices: np.ndarray,
    negatives_per_positive: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image_features: List[np.ndarray] = []
    text_features: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    image_batch: List[int] = []
    for image_index in batch_indices:
        candidate_pool = candidates.indices[image_index]
        mask = candidates.positive_mask[image_index]
        positive_positions = np.flatnonzero(mask)
        negative_positions = np.flatnonzero(~mask)
        if len(positive_positions) == 0 or len(negative_positions) < negatives_per_positive:
            continue
        positive_position = int(rng.choice(positive_positions))
        sampled_negatives = rng.choice(
            negative_positions, size=negatives_per_positive, replace=False
        )
        selected_positions = np.concatenate(([positive_position], sampled_negatives))
        selected_text_indices = candidate_pool[selected_positions]
        image_feature = candidates.query_features[image_index].astype(np.float32)
        image_features.append(np.repeat(image_feature[None, :], selected_positions.size, axis=0))
        text_features.append(candidates.candidate_features[selected_text_indices].astype(np.float32))
        selected_labels = np.zeros(selected_positions.size, dtype=np.float32)
        selected_labels[0] = 1.0
        labels.append(selected_labels)
        image_batch.append(int(image_index))
    if not image_features:
        raise RuntimeError("No training image had a positive in its Top-50 candidates")
    return (
        np.concatenate(image_features, axis=0),
        np.concatenate(text_features, axis=0),
        np.concatenate(labels, axis=0),
        np.asarray(image_batch, dtype=np.int64),
    )


def train_reranker(
    output_dir: Path,
    batch_images: int = 128,
    negatives_per_positive: int = 10,
    max_epochs: int = 3,
    max_steps: int = 0,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 30,
    positive_weight: float = 5.0,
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

    candidates = load_candidates("train", "i2t")
    _, image_to_texts = _annotation_maps("train")
    model = GatedPairReranker(
        input_dim=2048, hidden_dim=hidden_dim, dropout=dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = math.ceil(len(candidates.query_ids) / batch_images)
    planned_steps = max_epochs * steps_per_epoch
    if max_steps > 0:
        planned_steps = min(planned_steps, max_steps)

    def learning_rate_scale(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    positive_weight_tensor = torch.tensor(
        positive_weight, dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight_tensor)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    log_path.write_text("", encoding="utf-8")
    config = {
        "batch_images": batch_images,
        "negatives_per_positive": negatives_per_positive,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "planned_steps": planned_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "positive_weight": positive_weight,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
        "candidate_depth": TOPK,
        "candidate_recall_at_50": candidates.recall_at_k,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        order = np.random.permutation(len(candidates.query_ids))
        for begin in range(0, len(order), batch_images):
            if max_steps > 0 and global_step >= max_steps:
                break
            batch_indices = order[begin : begin + batch_images]
            image_features, text_features, labels, _ = _sample_training_candidates(
                candidates,
                batch_indices,
                negatives_per_positive,
                rng,
            )
            image_tensor = torch.from_numpy(image_features).to(device)
            text_tensor = torch.from_numpy(text_features).to(device)
            label_tensor = torch.from_numpy(labels).to(device)
            forward = pair_features(image_tensor, text_tensor)
            reverse = pair_features(text_tensor, image_tensor)
            logits = torch.cat((model(forward), model(reverse)), dim=0)
            targets = torch.cat((label_tensor, label_tensor), dim=0)
            loss = criterion(logits, targets)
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


def load_reranker(checkpoint: Path, device: torch.device) -> GatedPairReranker:
    payload = torch.load(checkpoint, map_location="cpu")
    config = payload.get("config", {})
    model = GatedPairReranker(
        input_dim=2048,
        hidden_dim=int(config.get("hidden_dim", 512)),
        dropout=float(config.get("dropout", 0.1)),
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def _score_candidate_pairs(
    model: GatedPairReranker,
    query_features: np.ndarray,
    candidate_features: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    direction: str,
    batch_rows: int = 8192,
) -> np.ndarray:
    total_rows = indices.shape[0] * indices.shape[1]
    scores = np.empty(total_rows, dtype=np.float32)
    with torch.no_grad():
        for flat_begin in range(0, total_rows, batch_rows):
            flat_end = min(flat_begin + batch_rows, total_rows)
            flat_rows = np.arange(flat_begin, flat_end)
            query_rows = flat_rows // indices.shape[1]
            candidate_positions = flat_rows % indices.shape[1]
            query_batch = query_features[query_rows].astype(np.float32)
            candidate_batch = candidate_features[
                indices[query_rows, candidate_positions]
            ].astype(np.float32)
            query_tensor = torch.from_numpy(query_batch).to(device)
            candidate_tensor = torch.from_numpy(candidate_batch).to(device)
            image_side, text_side = (
                (query_tensor, candidate_tensor)
                if direction == "i2t"
                else (candidate_tensor, query_tensor)
            )
            logits = model(pair_features(image_side, text_side))
            scores[flat_begin:flat_end] = logits.cpu().numpy()
    return scores.reshape(indices.shape)


def _candidate_reranked_ranks(
    reranker_scores: np.ndarray,
    positive_mask: np.ndarray,
    baseline_ranks: np.ndarray,
) -> np.ndarray:
    order = np.argsort(-reranker_scores, axis=1)
    ordered_positive = np.take_along_axis(positive_mask, order, axis=1)
    has_positive = ordered_positive.any(axis=1)
    first_positive = np.argmax(ordered_positive, axis=1) + 1
    return np.where(has_positive, first_positive, baseline_ranks)


def evaluate_reranker_split(
    split: str,
    checkpoint: Path,
    batch_rows: int = 8192,
    output_path: Path | None = None,
    experiment_name: str = "E2-top50-bce",
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model = load_reranker(checkpoint, device)
    text_to_image, image_to_texts = _annotation_maps(split)

    if not text_cache_path(split).is_file():
        prepare_text_features(split)
    for direction in ("i2t", "t2i"):
        if not candidate_cache_path(split, direction).is_file():
            build_candidates(split, direction)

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
    i2t_ranks = _candidate_reranked_ranks(
        i2t_scores, i2t.positive_mask, baseline_ranks["i2t_ranks"]
    )
    t2i_ranks = _candidate_reranked_ranks(
        t2i_scores, t2i.positive_mask, baseline_ranks["t2i_ranks"]
    )
    metrics = {
        "count": baseline_metrics["count"],
        "text_to_image": _rank_summary(t2i_ranks),
        "image_to_text": _rank_summary(i2t_ranks),
    }
    official_baseline_path = E2_RESULTS_ROOT / f"E1_{split}_metrics.json"
    if official_baseline_path.is_file():
        official_baseline = json.loads(
            official_baseline_path.read_text(encoding="utf-8")
        )["metrics"]
        comparison_reference = "E1 official metrics"
    else:
        official_baseline = baseline_metrics
        comparison_reference = "E1 metrics recomputed from FP16 feature cache"
    delta = {
        "text_to_image": {
            key: round(metrics["text_to_image"][key] - official_baseline["text_to_image"][key], 4)
            for key in ("R@1", "R@5", "R@10", "MRR")
        },
        "image_to_text": {
            key: round(metrics["image_to_text"][key] - official_baseline["image_to_text"][key], 4)
            for key in ("R@1", "R@5", "R@10", "MRR")
        },
    }
    result = {
        "experiment": experiment_name,
        "split": split,
        "checkpoint": str(checkpoint),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "image_cache": str(image_cache),
        "text_cache": str(text_cache),
        "top50_recall": {
            "text_to_image": t2i.recall_at_k,
            "image_to_text": i2t.recall_at_k,
        },
        "baseline": baseline_metrics,
        "comparison_reference": comparison_reference,
        "reranked": metrics,
        "delta_vs_E1": delta,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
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
    destination = output_path or E2_RESULTS_ROOT / f"E2_{split}_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def select_reranker_checkpoint(
    checkpoint_dir: Path,
    batch_rows: int = 8192,
) -> Dict[str, Any]:
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    final_checkpoint = checkpoint_dir / "final.pt"
    if final_checkpoint.is_file():
        checkpoints.append(final_checkpoint)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {checkpoint_dir}")

    candidates = []
    for checkpoint in checkpoints:
        result_path = (
            E2_RESULTS_ROOT / "checkpoints" / f"E2_valid_{checkpoint.stem}.json"
        )
        result = evaluate_reranker_split(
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
        candidates.append(
            {
                "checkpoint": str(checkpoint),
                "mean_recall": round(mean_recall, 4),
                "metrics": result["reranked"],
                "delta_vs_E1": result["delta_vs_E1"],
                "top50_recall": result["top50_recall"],
                "result_path": str(result_path),
            }
        )
    candidates.sort(key=lambda item: item["mean_recall"], reverse=True)
    summary = {
        "selection_split": "valid",
        "selection_metric": "mean of text-to-image and image-to-text R@1/R@5/R@10",
        "selected": candidates[0],
        "candidates": candidates,
    }
    destination = E2_RESULTS_ROOT / "E2_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
