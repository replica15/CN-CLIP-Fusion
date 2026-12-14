from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from .paths import (
    CLIP_WEIGHT,
    DATASET_ROOT,
    PROJECT_ROOT,
    VENDOR_ROOT,
)


RANK_KS = (1, 5, 10)


@dataclass
class SplitData:
    image_ids: np.ndarray
    image_features: np.ndarray
    text_ids: np.ndarray
    text_features: np.ndarray
    text_to_image: Dict[int, int]
    image_to_texts: Dict[int, List[int]]


@dataclass
class ExtractionTiming:
    model_load_seconds: float
    text_inference_seconds: float
    image_inference_seconds: float
    total_seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float


def _normalized_float32(features: torch.Tensor) -> np.ndarray:
    features = features.float()
    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return features.cpu().numpy().astype(np.float32, copy=False)


def _load_model(device: torch.device) -> torch.nn.Module:
    from cn_clip.clip.model import CLIP, convert_weights

    config_root = VENDOR_ROOT / "cn_clip" / "clip" / "model_configs"
    with (config_root / "ViT-B-16.json").open("r", encoding="utf-8") as handle:
        model_info = json.load(handle)
    if isinstance(model_info["vision_layers"], str):
        model_info["vision_layers"] = eval(model_info["vision_layers"])
    with (config_root / "RoBERTa-wwm-ext-base-chinese.json").open(
        "r", encoding="utf-8"
    ) as handle:
        model_info.update(json.load(handle))

    model = CLIP(**model_info)
    convert_weights(model)
    for parameter in model.parameters():
        parameter.data = parameter.data.float()
    model.to(device)

    checkpoint = torch.load(CLIP_WEIGHT, map_location="cpu")
    state_dict = checkpoint["state_dict"]
    if next(iter(state_dict.items()))[0].startswith("module"):
        state_dict = {
            key[len("module.") :]: value
            for key, value in state_dict.items()
            if "bert.pooler" not in key
        }
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _extract_features(
    split: str, batch_size: int, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ExtractionTiming]:
    from cn_clip.eval.data import get_eval_img_dataset, get_eval_txt_dataset

    lmdb_root = DATASET_ROOT / "processed" / "lmdb" / split / "imgs"
    text_path = DATASET_ROOT / "processed" / f"{split}_texts.jsonl"
    args = SimpleNamespace(
        image_data=str(lmdb_root),
        text_data=str(text_path),
        img_batch_size=batch_size,
        text_batch_size=batch_size,
        vision_model="ViT-B-16",
    )

    start = time.perf_counter()
    model = _load_model(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model_seconds = time.perf_counter() - start

    text_data = get_eval_txt_dataset(args, max_txt_length=52)
    image_data = get_eval_img_dataset(args)

    text_ids_list: List[int] = []
    text_batches: List[np.ndarray] = []
    start = time.perf_counter()
    with torch.no_grad():
        for text_ids, texts in text_data.dataloader:
            texts = texts.to(device, non_blocking=True)
            text_features = model(None, texts)
            text_batches.append(_normalized_float32(text_features))
            text_ids_list.extend(int(value) for value in text_ids.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    text_seconds = time.perf_counter() - start

    image_ids_list: List[int] = []
    image_batches: List[np.ndarray] = []
    start = time.perf_counter()
    with torch.no_grad():
        for image_ids, images in image_data.dataloader:
            images = images.to(device, non_blocking=True)
            image_features = model(images, None)
            image_batches.append(_normalized_float32(image_features))
            image_ids_list.extend(int(value) for value in image_ids.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    image_seconds = time.perf_counter() - start

    total_seconds = model_seconds + text_seconds + image_seconds
    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
    else:
        peak_allocated = 0.0
        peak_reserved = 0.0

    return (
        np.asarray(image_ids_list, dtype=np.int64),
        np.concatenate(image_batches, axis=0),
        np.asarray(text_ids_list, dtype=np.int64),
        np.concatenate(text_batches, axis=0),
        ExtractionTiming(
            model_load_seconds=round(model_seconds, 3),
            text_inference_seconds=round(text_seconds, 3),
            image_inference_seconds=round(image_seconds, 3),
            total_seconds=round(total_seconds, 3),
            peak_allocated_mib=round(peak_allocated, 1),
            peak_reserved_mib=round(peak_reserved, 1),
        ),
    )


def _load_annotations(split: str) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    annotations = DATASET_ROOT / "processed" / f"{split}_texts.jsonl"
    text_to_image: Dict[int, int] = {}
    image_to_texts: Dict[int, List[int]] = {}
    with annotations.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            text_id = int(item["text_id"])
            image_ids = [int(value) for value in item["image_ids"]]
            if len(image_ids) != 1:
                raise ValueError(f"Expected one image for text {text_id}: {image_ids}")
            image_id = image_ids[0]
            text_to_image[text_id] = image_id
            image_to_texts.setdefault(image_id, []).append(text_id)
    return text_to_image, image_to_texts


def _rank_summary(ranks: np.ndarray) -> Dict[str, float]:
    summary = {
        f"R@{k}": round(float(np.mean(ranks <= k) * 100.0), 4)
        for k in RANK_KS
    }
    summary["MRR"] = round(float(np.mean(1.0 / ranks) * 100.0), 4)
    summary["median_rank"] = int(np.median(ranks))
    summary["mean_rank"] = round(float(np.mean(ranks)), 4)
    return summary


def compute_metrics(
    image_ids: np.ndarray,
    image_features: np.ndarray,
    text_ids: np.ndarray,
    text_features: np.ndarray,
    text_to_image: Dict[int, int],
    image_to_texts: Dict[int, List[int]],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    image_position = {int(value): index for index, value in enumerate(image_ids)}
    text_position = {int(value): index for index, value in enumerate(text_ids)}

    missing_images = sorted(set(text_to_image.values()) - set(image_position))
    missing_texts = sorted(set(text_to_image) - set(text_position))
    if missing_images or missing_texts:
        raise ValueError(
            f"Feature/annotation mismatch: {len(missing_images)} missing images, "
            f"{len(missing_texts)} missing texts"
        )

    scores = text_features.astype(np.float32) @ image_features.astype(np.float32).T

    t2i_targets = np.asarray(
        [image_position[text_to_image[int(text_id)]] for text_id in text_ids],
        dtype=np.int64,
    )
    t2i_positive_scores = scores[np.arange(len(text_ids)), t2i_targets]
    t2i_ranks = 1 + np.count_nonzero(
        scores > t2i_positive_scores[:, None], axis=1
    )

    i2t_positive_scores = []
    positive_counts = []
    for image_id in image_ids:
        positives = image_to_texts.get(int(image_id))
        if not positives:
            raise ValueError(f"No captions for image {image_id}")
        positive_counts.append(len(positives))
        i2t_positive_scores.append(
            max(scores[text_position[text_id], image_position[int(image_id)]] for text_id in positives)
        )
    i2t_positive_scores_array = np.asarray(i2t_positive_scores, dtype=np.float32)
    i2t_ranks = 1 + np.count_nonzero(
        scores.T > i2t_positive_scores_array[:, None], axis=1
    )

    metrics = {
        "count": {
            "images": int(len(image_ids)),
            "texts": int(len(text_ids)),
            "average_captions_per_image": round(
                float(np.mean(positive_counts)), 4
            ),
        },
        "text_to_image": _rank_summary(t2i_ranks),
        "image_to_text": _rank_summary(i2t_ranks),
    }
    arrays = {
        "scores": scores,
        "t2i_ranks": t2i_ranks,
        "i2t_ranks": i2t_ranks,
        "t2i_targets": t2i_targets,
    }
    return metrics, arrays


def _topk(scores: np.ndarray, k: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    indices = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, indices, axis=1)
    order = np.argsort(-values, axis=1)
    return (
        np.take_along_axis(indices, order, axis=1).astype(np.int32),
        np.take_along_axis(values, order, axis=1).astype(np.float32),
    )


def run_e0(
    split: str = "test",
    batch_size: int = 32,
    device_name: str = "auto",
    force: bool = False,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    start = time.perf_counter()
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    experiment_root = PROJECT_ROOT / "experiments" / "E0"
    experiment_root.mkdir(parents=True, exist_ok=True)
    features_path = experiment_root / f"{split}_features.npz"

    if features_path.is_file() and not force:
        with np.load(features_path) as cached:
            image_ids = cached["image_ids"]
            image_features = cached["image_features"]
            text_ids = cached["text_ids"]
            text_features = cached["text_features"]
            timing = ExtractionTiming(**json.loads(str(cached["timing_json"])))
        cache_hit = True
    else:
        image_ids, image_features, text_ids, text_features, timing = _extract_features(
            split, batch_size, device
        )
        np.savez_compressed(
            features_path,
            image_ids=image_ids,
            image_features=image_features,
            text_ids=text_ids,
            text_features=text_features,
            timing_json=np.asarray(json.dumps(asdict(timing))),
        )
        cache_hit = False

    text_to_image, image_to_texts = _load_annotations(split)
    evaluation_start = time.perf_counter()
    metrics, ranking_arrays = compute_metrics(
        image_ids,
        image_features,
        text_ids,
        text_features,
        text_to_image,
        image_to_texts,
    )
    t2i_top50, t2i_top50_scores = _topk(ranking_arrays["scores"], 50)
    i2t_top50, i2t_top50_scores = _topk(ranking_arrays["scores"].T, 50)
    evaluation_seconds = time.perf_counter() - evaluation_start

    np.savez_compressed(
        experiment_root / f"{split}_top50.npz",
        image_ids=image_ids,
        text_ids=text_ids,
        t2i_top50_indices=t2i_top50,
        t2i_top50_scores=t2i_top50_scores,
        i2t_top50_indices=i2t_top50,
        i2t_top50_scores=i2t_top50_scores,
    )

    result = {
        "experiment": "E0-zero-shot-dual-tower",
        "project_root": str(PROJECT_ROOT),
        "split": split,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "model": {
            "name": "Chinese-CLIP ViT-B/16",
            "vision_model": "ViT-B-16",
            "text_model": "RoBERTa-wwm-ext-base-chinese",
            "checkpoint": str(CLIP_WEIGHT),
            "precision": "fp32",
            "batch_size": batch_size,
        },
        "cache_hit": cache_hit,
        "features_path": str(features_path),
        "top50_path": str(experiment_root / f"{split}_top50.npz"),
        "timing": asdict(timing),
        "evaluation_seconds": round(evaluation_seconds, 3),
        "wall_seconds": round(time.perf_counter() - start, 3),
        "metrics": metrics,
    }

    destination = output_path or (
        PROJECT_ROOT / "results" / "data" / f"E0_{split}_metrics.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result
