from __future__ import annotations

import gc
import json
import math
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import lmdb
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .e0 import _load_model, compute_metrics
from .paths import CLIP_WEIGHT, DATASET_ROOT, LMDB_ROOT, PROJECT_ROOT


E0_ROOT = PROJECT_ROOT / "experiments" / "E0"
E1_ROOT = PROJECT_ROOT / "experiments" / "E1"
E1_RESULTS_ROOT = PROJECT_ROOT / "results" / "data"
E1_RANK_REFERENCE_ROOT = E1_RESULTS_ROOT / "reference"
LORA_TARGETS = ("query", "value")


@dataclass
class TextEncoderBundle:
    model: Any
    projection: torch.nn.Parameter
    logit_scale: float
    parameters_trainable: int
    parameters_total: int
    device: torch.device


def _adapter_parameters(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_text_encoder(
    device: torch.device,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> TextEncoderBundle:
    from peft import LoraConfig, LoraModel

    full_model = _load_model(torch.device("cpu"))
    text_tower = full_model.bert
    projection = torch.nn.Parameter(
        full_model.text_projection.detach().clone(), requires_grad=False
    )
    logit_scale = float(full_model.logit_scale.detach().exp().item())
    for parameter in text_tower.parameters():
        parameter.requires_grad = False

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(LORA_TARGETS),
        bias="none",
    )
    wrapped = LoraModel(text_tower, {"default": config}, "default")
    del full_model
    gc.collect()
    wrapped.to(device)
    projection = projection.to(device)

    trainable = sum(p.numel() for p in _adapter_parameters(wrapped))
    total = sum(p.numel() for p in wrapped.parameters())
    return TextEncoderBundle(
        model=wrapped,
        projection=projection,
        logit_scale=logit_scale,
        parameters_trainable=trainable,
        parameters_total=total,
        device=device,
    )


def _autocast(device: torch.device):
    enabled = device.type == "cuda"
    return torch.cuda.amp.autocast(enabled=enabled, dtype=torch.float16)


def encode_text_tokens(
    bundle: TextEncoderBundle, tokens: torch.Tensor
) -> torch.Tensor:
    from cn_clip.clip import _tokenizer

    tokens = tokens.to(bundle.device, non_blocking=True)
    attention_mask = tokens.ne(_tokenizer.vocab["[PAD]"])
    with _autocast(bundle.device):
        output = bundle.model(tokens, attention_mask=attention_mask)
        hidden = output[0] if isinstance(output, tuple) else output.last_hidden_state
    features = hidden[:, 0, :].float() @ bundle.projection.float()
    return F.normalize(features.float(), dim=-1)


def encode_texts(
    bundle: TextEncoderBundle,
    texts: Sequence[str],
    batch_size: int,
    desc: str = "texts",
) -> np.ndarray:
    import cn_clip.clip as clip
    from cn_clip.eval.data import _preprocess_text

    all_tokens = clip.tokenize(
        [_preprocess_text(str(text)) for text in texts], context_length=52
    )
    features: List[np.ndarray] = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = all_tokens[start : start + batch_size]
            encoded = encode_text_tokens(bundle, batch)
            features.append(encoded.cpu().numpy())
    return np.concatenate(features, axis=0).astype(np.float32, copy=False)


def multi_positive_contrastive_loss(
    logits: torch.Tensor, image_ids: torch.Tensor
) -> torch.Tensor:
    same_image = image_ids[:, None].eq(image_ids[None, :])
    positive_logits = logits.masked_fill(~same_image, -float("inf"))
    text_loss = (
        torch.logsumexp(logits, dim=1) - torch.logsumexp(positive_logits, dim=1)
    ).mean()
    positive_logits_t = logits.t().masked_fill(~same_image.t(), -float("inf"))
    image_loss = (
        torch.logsumexp(logits.t(), dim=1)
        - torch.logsumexp(positive_logits_t, dim=1)
    ).mean()
    return (text_loss + image_loss) * 0.5


def image_cache_path(split: str) -> Path:
    if split == "test":
        e0_path = E0_ROOT / "test_features.npz"
        if e0_path.is_file():
            return e0_path
    return E1_ROOT / f"{split}_image_features.npz"


def canonical_rank_reference_path(split: str) -> Path:
    """Return the official E1 per-query rank reference for one split."""

    return E1_RANK_REFERENCE_ROOT / f"E1_{split}_official_ranks.npz"


def save_rank_reference(
    split: str,
    image_ids: np.ndarray,
    text_ids: np.ndarray,
    metrics: Dict[str, Any],
    rank_arrays: Dict[str, np.ndarray],
    destination: Path | None = None,
) -> Path:
    """Persist the exact E1 ranks used by the official metric evaluation."""

    output_path = destination or canonical_rank_reference_path(split)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        split=np.asarray(split),
        image_ids=np.asarray(image_ids, dtype=np.int64),
        text_ids=np.asarray(text_ids, dtype=np.int64),
        t2i_ranks=np.asarray(rank_arrays["t2i_ranks"], dtype=np.int64),
        i2t_ranks=np.asarray(rank_arrays["i2t_ranks"], dtype=np.int64),
        t2i_targets=np.asarray(rank_arrays["t2i_targets"], dtype=np.int64),
        metrics_json=np.asarray(
            json.dumps(metrics, ensure_ascii=False, sort_keys=True)
        ),
        reference_protocol=np.asarray(
            "official E1 dynamic text inference; compute_metrics rank definition"
        ),
    )
    return output_path


def load_image_cache(split: str) -> Tuple[np.ndarray, np.ndarray, Path]:
    path = image_cache_path(split)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing image feature cache for {split}: {path}. "
            "Run scripts/prepare_e1.py first."
        )
    with np.load(path) as cached:
        image_ids = cached["image_ids"].astype(np.int64)
        image_features = cached["image_features"].astype(np.float16)
    return image_ids, image_features, path


def prepare_image_features(
    split: str,
    batch_size: int,
    force: bool = False,
) -> Dict[str, Any]:
    destination = E1_ROOT / f"{split}_image_features.npz"
    if destination.is_file() and not force:
        with np.load(destination) as cached:
            return {
                "split": split,
                "status": "cached",
                "path": str(destination),
                "images": int(len(cached["image_ids"])),
            }

    from cn_clip.eval.data import get_eval_img_dataset

    E1_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = SimpleNamespace(
        image_data=str(LMDB_ROOT / split / "imgs"),
        vision_model="ViT-B-16",
        img_batch_size=batch_size,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model = _load_model(device)
    model_load_seconds = time.perf_counter() - start
    dataset = get_eval_img_dataset(args)

    image_ids: List[int] = []
    image_batches: List[np.ndarray] = []
    inference_start = time.perf_counter()
    with torch.no_grad():
        for batch_ids, images in tqdm(
            dataset.dataloader, desc=f"{split} image features"
        ):
            images = images.to(device, non_blocking=True)
            features = model(images, None).float()
            features = F.normalize(features, dim=-1)
            image_batches.append(
                features.cpu().numpy().astype(np.float16, copy=False)
            )
            image_ids.extend(int(value) for value in batch_ids.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_start
    features_array = np.concatenate(image_batches, axis=0)
    ids_array = np.asarray(image_ids, dtype=np.int64)

    timing = {
        "model_load_seconds": round(model_load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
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
    np.savez_compressed(
        destination,
        image_ids=ids_array,
        image_features=features_array,
        timing_json=np.asarray(json.dumps(timing)),
    )
    return {
        "split": split,
        "status": "created",
        "path": str(destination),
        "images": int(len(ids_array)),
        "timing": timing,
    }


def load_train_pairs() -> Tuple[List[int], List[str]]:
    pairs_path = LMDB_ROOT / "train" / "pairs"
    image_ids: List[int] = []
    texts: List[str] = []
    with lmdb.open(
        str(pairs_path),
        readonly=True,
        create=False,
        lock=False,
        readahead=False,
        meminit=False,
    ) as environment:
        with environment.begin(write=False, buffers=True) as transaction:
            count = int(transaction.get(b"num_samples").tobytes().decode("utf-8"))
            for index in tqdm(range(count), desc="load train pairs"):
                value = transaction.get(str(index).encode("utf-8"))
                if value is None:
                    raise KeyError(f"Missing training pair {index}")
                image_id, _text_id, text = pickle.loads(value.tobytes())
                image_ids.append(int(image_id))
                texts.append(str(text))
    return image_ids, texts


def save_lora_checkpoint(
    path: Path,
    bundle: TextEncoderBundle,
    step: int,
    metadata: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    adapter_state = {
        name: value.detach().cpu()
        for name, value in bundle.model.state_dict().items()
        if "lora_" in name
    }
    torch.save(
        {
            "step": step,
            "adapter_state": adapter_state,
            "metadata": metadata,
        },
        path,
    )


def load_lora_checkpoint(bundle: TextEncoderBundle, path: Path) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu")
    missing, unexpected = bundle.model.load_state_dict(
        payload["adapter_state"], strict=False
    )
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys: {unexpected[:5]}")
    lora_missing = [name for name in missing if "lora_" in name]
    if lora_missing:
        raise RuntimeError(f"Missing LoRA keys: {lora_missing[:5]}")
    return payload.get("metadata", {})


def train_lora(
    output_dir: Path,
    batch_size: int = 64,
    gradient_accumulation_steps: int = 1,
    max_epochs: int = 1,
    max_steps: int = 0,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    seed: int = 42,
    log_interval: int = 50,
    save_interval: int = 500,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    image_ids, raw_texts = load_train_pairs()
    cache_ids, cache_features, cache_path = load_image_cache("train")
    cache_index = {int(image_id): index for index, image_id in enumerate(cache_ids)}
    missing = sorted(set(image_ids) - set(cache_index))
    if missing:
        raise ValueError(f"{len(missing)} training images are absent from image cache")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_text_encoder(
        device=device,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    import cn_clip.clip as clip
    from cn_clip.eval.data import _preprocess_text

    token_start = time.perf_counter()
    tokens = clip.tokenize(
        [_preprocess_text(text) for text in raw_texts], context_length=52
    )
    tokenization_seconds = time.perf_counter() - token_start

    image_positions = np.asarray(
        [cache_index[image_id] for image_id in image_ids], dtype=np.int64
    )
    image_features = torch.from_numpy(cache_features.astype(np.float16)).to(device)

    parameters = _adapter_parameters(bundle.model)
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = math.ceil(len(image_ids) / batch_size)
    planned_steps = max_epochs * steps_per_epoch
    if max_steps > 0:
        planned_steps = min(planned_steps, max_steps)

    def learning_rate_scale(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.jsonl"
    config = {
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "planned_steps": planned_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_targets": list(LORA_TARGETS),
        "parameters_trainable": bundle.parameters_trainable,
        "parameters_total": bundle.parameters_total,
        "parameters_trainable_percent": round(
            bundle.parameters_trainable / bundle.parameters_total * 100.0, 4
        ),
        "image_cache": str(cache_path),
        "checkpoint_source": str(CLIP_WEIGHT),
        "tokenization_seconds": round(tokenization_seconds, 3),
        "train_pairs": len(image_ids),
        "steps_per_epoch": steps_per_epoch,
        "seed": seed,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    bundle.model.train()
    global_step = 0
    running_loss = 0.0
    running_steps = 0
    optimizer.zero_grad(set_to_none=True)
    training_start = time.perf_counter()
    log_path.write_text("", encoding="utf-8")

    for epoch in range(max_epochs):
        order = np.random.permutation(len(image_ids))
        for batch_start in range(0, len(order), batch_size):
            if max_steps > 0 and global_step >= max_steps:
                break
            batch_indices = order[batch_start : batch_start + batch_size]
            batch_tokens = tokens[batch_indices]
            batch_image_ids = torch.as_tensor(
                [image_ids[index] for index in batch_indices],
                dtype=torch.long,
                device=device,
            )
            batch_features = image_features[
                torch.as_tensor(
                    image_positions[batch_indices], dtype=torch.long, device=device
                )
            ].float()

            text_features = encode_text_tokens(bundle, batch_tokens)
            logits = (
                bundle.logit_scale * text_features @ batch_features.t()
            )
            loss = multi_positive_contrastive_loss(logits, batch_image_ids)
            scaler.scale(loss / gradient_accumulation_steps).backward()

            running_loss += float(loss.detach())
            running_steps += 1
            if (global_step + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            global_step += 1
            if global_step % log_interval == 0 or global_step == planned_steps:
                elapsed = time.perf_counter() - training_start
                row = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(running_loss / max(1, running_steps), 6),
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": round(elapsed, 3),
                    "steps_per_second": round(global_step / max(elapsed, 1e-9), 4),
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
                running_steps = 0

            if global_step % save_interval == 0:
                save_lora_checkpoint(
                    output_dir / "checkpoints" / f"step_{global_step:06d}.pt",
                    bundle,
                    global_step,
                    config,
                )
        if max_steps > 0 and global_step >= max_steps:
            break

    if global_step % gradient_accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    final_path = output_dir / "checkpoints" / "final.pt"
    save_lora_checkpoint(final_path, bundle, global_step, config)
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
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def evaluate_split(
    split: str,
    checkpoint: Path | None,
    batch_size: int = 64,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    build_start = time.perf_counter()
    bundle = build_text_encoder(device=device)
    metadata = (
        load_lora_checkpoint(bundle, checkpoint)
        if checkpoint is not None
        else {"adapter": "none"}
    )
    bundle.model.eval()
    model_load_seconds = time.perf_counter() - build_start

    text_path = DATASET_ROOT / "processed" / f"{split}_texts.jsonl"
    records = [
        json.loads(line)
        for line in text_path.read_text(encoding="utf-8").splitlines()
    ]
    text_ids = np.asarray([int(record["text_id"]) for record in records], dtype=np.int64)
    texts = [str(record["text"]) for record in records]
    inference_start = time.perf_counter()
    text_features = encode_texts(
        bundle, texts, batch_size=batch_size, desc=f"{split} adapted text features"
    )
    inference_seconds = time.perf_counter() - inference_start

    image_ids, image_features, image_cache = load_image_cache(split)
    text_to_image: Dict[int, int] = {}
    image_to_texts: Dict[int, List[int]] = {}
    for record in records:
        text_id = int(record["text_id"])
        image_id = int(record["image_ids"][0])
        text_to_image[text_id] = image_id
        image_to_texts.setdefault(image_id, []).append(text_id)

    metrics, rank_arrays = compute_metrics(
        image_ids,
        image_features.astype(np.float32),
        text_ids,
        text_features,
        text_to_image,
        image_to_texts,
    )
    rank_reference = save_rank_reference(
        split=split,
        image_ids=image_ids,
        text_ids=text_ids,
        metrics=metrics,
        rank_arrays=rank_arrays,
    )
    result = {
        "experiment": "E1-text-lora" if checkpoint is not None else "E0-text-baseline",
        "split": split,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "image_cache": str(image_cache),
        "model_load_seconds": round(model_load_seconds, 3),
        "text_inference_seconds": round(inference_seconds, 3),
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
        "metrics": metrics,
        "rank_reference": str(rank_reference),
        "training_metadata": metadata,
    }

    baseline_path = E1_RESULTS_ROOT / f"E0_{split}_metrics.json"
    if checkpoint is not None and baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        result["delta_vs_E0"] = {
            direction: {
                metric: round(
                    metrics[direction][metric]
                    - baseline["metrics"][direction][metric],
                    4,
                )
                for metric in ("R@1", "R@5", "R@10", "MRR")
            }
            for direction in ("text_to_image", "image_to_text")
        }

    destination = output_path or E1_RESULTS_ROOT / f"E1_{split}_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def select_checkpoint_on_validation(
    checkpoint_dir: Path,
    batch_size: int = 64,
) -> Dict[str, Any]:
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    final_checkpoint = checkpoint_dir / "final.pt"
    if final_checkpoint.is_file():
        checkpoints.append(final_checkpoint)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {checkpoint_dir}")

    candidates = []
    for checkpoint in checkpoints:
        stem = checkpoint.stem
        result_path = E1_RESULTS_ROOT / "checkpoints" / f"E1_valid_{stem}.json"
        result = evaluate_split(
            split="valid",
            checkpoint=checkpoint,
            batch_size=batch_size,
            output_path=result_path,
        )
        directions = ("text_to_image", "image_to_text")
        mean_recall = sum(
            result["metrics"][direction][metric]
            for direction in directions
            for metric in ("R@1", "R@5", "R@10")
        ) / 6.0
        candidates.append(
            {
                "checkpoint": str(checkpoint),
                "mean_recall": round(mean_recall, 4),
                "metrics": result["metrics"],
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
    destination = E1_RESULTS_ROOT / "E1_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
