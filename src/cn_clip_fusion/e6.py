from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

from .e0 import _rank_summary
from .e1 import build_text_encoder, encode_texts, load_lora_checkpoint
from .e2 import _candidate_reranked_ranks
from .e5 import (
    E5_SEEDS,
    FusionScoreBundle,
    build_fusion_score_bundle,
    default_checkpoint,
    fuse_residual_scores,
    macro_recall,
    metrics_from_fusion_bundle,
    _metric_delta,
    _relative_path,
    _sha256_file,
)
from .paths import DATASET_ROOT, PROJECT_ROOT


E6_ROOT = PROJECT_ROOT / "experiments" / "E6"
E6_RESULTS_ROOT = PROJECT_ROOT / "docs" / "results"
E1_ADAPTER = PROJECT_ROOT / "artifacts" / "adapters" / "e1_text_lora" / "final.pt"
E6_CHECKPOINTS = {
    seed: default_checkpoint(seed)
    for seed in E5_SEEDS
}
DEFAULT_ATTRIBUTE_WEIGHTS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0)
DIRECTIONS = ("text_to_image", "image_to_text")
METRICS = ("R@1", "R@5", "R@10", "MRR")


ATTRIBUTE_LEXICON = (
    (
        "颜色",
        {
            "粉红色": "粉色",
            "粉红": "粉色",
            "红色": "红色",
            "蓝色": "蓝色",
            "绿色": "绿色",
            "黄色": "黄色",
            "紫色": "紫色",
            "橙色": "橙色",
            "黑色": "黑色",
            "白色": "白色",
            "灰色": "灰色",
            "棕色": "棕色",
            "褐色": "棕色",
            "金色": "金色",
            "银色": "银色",
            "彩色": "彩色",
        },
    ),
    (
        "场景",
        {
            "游泳池": "游泳池",
            "池塘": "池塘",
            "厨房": "厨房",
            "餐厅": "餐厅",
            "街道": "街道",
            "街头": "街道",
            "公园": "公园",
            "海滩": "海滩",
            "沙滩": "海滩",
            "森林": "森林",
            "树林": "树林",
            "雪地": "雪地",
            "水面": "水面",
            "水里": "水面",
            "水中": "水面",
            "海洋": "海洋",
            "湖边": "湖边",
            "室内": "室内",
            "室外": "室外",
            "房间": "房间",
            "商店": "商店",
            "体育场": "体育场",
            "学校": "学校",
            "车站": "车站",
            "机场": "机场",
            "后院": "院子",
            "院子": "院子",
            "房子": "房子",
        },
    ),
    (
        "人物",
        {
            "男人": "男人",
            "女人": "女人",
            "男孩": "男孩",
            "女孩": "女孩",
            "孩子": "孩子",
            "儿童": "儿童",
            "婴儿": "婴儿",
            "宝宝": "婴儿",
            "老人": "老人",
            "女士": "女人",
            "男子": "男人",
            "女士们": "女人",
            "厨师": "厨师",
            "顾客": "顾客",
            "人": "人",
        },
    ),
    (
        "动物",
        {
            "动物": "动物",
            "狗": "狗",
            "猫": "猫",
            "马": "马",
            "鸟": "鸟",
            "鱼": "鱼",
        },
    ),
    (
        "物体",
        {
            "自行车": "自行车",
            "摩托车": "摩托车",
            "摩托": "摩托车",
            "汽车": "汽车",
            "公交车": "公交车",
            "火车": "火车",
            "飞机": "飞机",
            "船": "船",
            "汉堡": "汉堡",
            "食物": "食物",
            "气球": "气球",
            "玩具": "玩具",
            "幻灯片": "滑梯",
            "滑梯": "滑梯",
            "球": "球",
            "电脑": "电脑",
            "手机": "手机",
            "书": "书",
            "椅子": "椅子",
            "桌子": "桌子",
            "帽子": "帽子",
            "眼镜": "眼镜",
            "鞋子": "鞋子",
            "短裤": "短裤",
            "裤子": "裤子",
            "裙子": "裙子",
            "衣服": "衣服",
            "衬衫": "衬衫",
            "恤衫": "恤衫",
        },
    ),
    (
        "动作",
        {
            "穿着": "穿",
            "拥抱": "拥抱",
            "抱着": "抱",
            "骑": "骑",
            "站": "站",
            "坐": "坐",
            "奔跑": "跑",
            "跑": "跑",
            "走": "走",
            "跳": "跳",
            "拿": "拿",
            "举起": "举",
            "望着": "看",
            "看着": "看",
            "微笑": "笑",
            "笑": "笑",
            "准备": "准备",
            "漂浮": "漂浮",
            "游泳": "游泳",
            "烹饪": "烹饪",
            "滑": "滑",
            "掉落": "掉",
            "掉": "掉",
            "熟睡": "熟睡",
            "睡": "睡",
            "吃": "吃",
            "喝": "喝",
        },
    ),
    (
        "图案",
        {
            "条纹": "条纹",
            "圆形": "圆形",
            "方形": "方形",
            "花纹": "花纹",
            "格子": "格子",
        },
    ),
)


def _caption_records(split: str) -> List[Dict[str, Any]]:
    path = DATASET_ROOT / "processed" / f"{split}_texts.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def attribute_cache_path(split: str) -> Path:
    return E6_ROOT / f"{split}_attribute_text_features.npz"


def extract_attributes(text: str) -> Dict[str, List[str]]:
    normalized = str(text)
    attributes: Dict[str, List[str]] = {}
    for category, synonyms in ATTRIBUTE_LEXICON:
        values: List[str] = []
        occupied: List[Tuple[int, int]] = []
        for synonym in sorted(synonyms, key=len, reverse=True):
            start = normalized.find(synonym) if synonym else -1
            while start >= 0:
                end = start + len(synonym)
                overlaps = any(
                    start < used_end and end > used_start
                    for used_start, used_end in occupied
                )
                if not overlaps:
                    occupied.append((start, end))
                    canonical = synonyms[synonym]
                    if canonical not in values:
                        values.append(canonical)
                start = normalized.find(synonym, start + 1)
        if values:
            attributes[category] = values

    quantities: List[str] = []
    for match in re.findall(r"(\d+)\s*(?:个|位|名|只|辆|张|件|人)", normalized):
        value = f"数字{match}"
        if value not in quantities:
            quantities.append(value)
    for phrase, canonical in (
        ("一群人", "一群"),
        ("一群", "一群"),
        ("两家人", "两家"),
        ("两家", "两家"),
        ("两名", "两名"),
        ("两个", "两个"),
        ("三个", "三个"),
        ("几个", "几个"),
        ("多个", "多个"),
        ("许多", "许多"),
    ):
        if phrase in normalized and canonical not in quantities:
            quantities.append(canonical)
    if quantities:
        attributes["数量"] = quantities
    return attributes


def structured_attribute_text(text: str) -> Tuple[str, bool]:
    attributes = extract_attributes(text)
    if not attributes:
        return str(text), True
    parts = [
        f"{category}:{' '.join(values)}"
        for category, values in attributes.items()
    ]
    return "；".join(parts), False


def _normalize_weights(weights: Iterable[float]) -> Tuple[float, ...]:
    normalized = tuple(sorted({round(float(weight), 8) for weight in weights}))
    if not normalized or normalized[0] < 0:
        raise ValueError("attribute weights must be non-empty and non-negative")
    return normalized


def prepare_attribute_features(
    split: str,
    batch_size: int = 64,
    force: bool = False,
) -> Dict[str, Any]:
    destination = attribute_cache_path(split)
    if destination.is_file() and not force:
        with np.load(destination) as cached:
            return {
                "split": split,
                "status": "cached",
                "path": str(destination),
                "texts": int(len(cached["text_ids"])),
                "coverage": float(cached["coverage"]),
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    bundle = build_text_encoder(device=device)
    load_lora_checkpoint(bundle, E1_ADAPTER)
    bundle.model.eval()

    records = _caption_records(split)
    text_ids = np.asarray([int(item["text_id"]) for item in records], dtype=np.int64)
    captions = [str(item["text"]) for item in records]
    structured = [structured_attribute_text(caption) for caption in captions]
    texts = [value[0] for value in structured]
    fallback_mask = np.asarray([value[1] for value in structured], dtype=np.bool_)
    coverage = float(100.0 * (1.0 - fallback_mask.mean()))
    features = encode_texts(
        bundle,
        texts,
        batch_size=batch_size,
        desc=f"{split} E6 attribute text features",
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
        attribute_features=features,
        structured_texts=np.asarray(json.dumps(texts, ensure_ascii=False)),
        fallback_mask=fallback_mask,
        coverage=np.asarray(coverage),
        timing_json=np.asarray(json.dumps(timing)),
    )
    return {
        "split": split,
        "status": "created",
        "path": str(destination),
        "texts": int(len(text_ids)),
        "coverage": coverage,
        "fallback_count": int(fallback_mask.sum()),
        "timing": timing,
    }


def load_attribute_features(split: str) -> Tuple[np.ndarray, np.ndarray, float, Path]:
    path = attribute_cache_path(split)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing E6 attribute feature cache for {split}: {path}. "
            "Run scripts/prepare_e6.py first."
        )
    with np.load(path) as cached:
        text_ids = cached["text_ids"].astype(np.int64)
        features = cached["attribute_features"].astype(np.float16)
        coverage = float(cached["coverage"])
    return text_ids, features, coverage, path


def _candidate_dot_rows(
    query_features: np.ndarray,
    candidate_features: np.ndarray,
    indices: np.ndarray,
    batch_rows: int = 512,
) -> np.ndarray:
    scores = np.empty(indices.shape, dtype=np.float32)
    for begin in range(0, len(indices), batch_rows):
        end = min(begin + batch_rows, len(indices))
        query_batch = query_features[begin:end].astype(np.float32)
        candidate_batch = candidate_features[indices[begin:end]].astype(np.float32)
        scores[begin:end] = np.einsum(
            "bij,bij->bi",
            query_batch[:, None, :],
            candidate_batch,
        )
    return scores


@dataclass
class E6ScoreBundle:
    split: str
    checkpoint: Path
    e5_bundle: FusionScoreBundle
    i2t_e5_scores: np.ndarray
    t2i_e5_scores: np.ndarray
    i2t_attribute_scores: np.ndarray
    t2i_attribute_scores: np.ndarray
    attribute_coverage: float
    attribute_cache: Path
    bundle_seconds: float
    peak_allocated_mib: float
    peak_reserved_mib: float


def build_e6_score_bundle(
    split: str,
    checkpoint: Path,
    batch_rows: int = 8192,
) -> E6ScoreBundle:
    start = time.perf_counter()
    e5_bundle = build_fusion_score_bundle(
        split=split,
        checkpoint=checkpoint,
        batch_rows=batch_rows,
    )
    text_ids, attribute_features, coverage, attribute_cache = load_attribute_features(split)
    if not np.array_equal(text_ids, e5_bundle.i2t.candidate_ids):
        raise ValueError("E6 attribute text ids do not match image-to-text candidates")
    if not np.array_equal(text_ids, e5_bundle.t2i.query_ids):
        raise ValueError("E6 attribute text ids do not match text-to-image queries")

    i2t_e5_scores = fuse_residual_scores(
        e5_bundle.i2t_reranker_scores,
        e5_bundle.i2t.scores,
        0.20,
    )
    t2i_e5_scores = fuse_residual_scores(
        e5_bundle.t2i_reranker_scores,
        e5_bundle.t2i.scores,
        0.20,
    )
    i2t_attribute_scores = _candidate_dot_rows(
        e5_bundle.i2t.query_features,
        attribute_features,
        e5_bundle.i2t.indices,
    )
    t2i_attribute_scores = _candidate_dot_rows(
        attribute_features,
        e5_bundle.t2i.candidate_features,
        e5_bundle.t2i.indices,
    )
    return E6ScoreBundle(
        split=split,
        checkpoint=checkpoint,
        e5_bundle=e5_bundle,
        i2t_e5_scores=i2t_e5_scores,
        t2i_e5_scores=t2i_e5_scores,
        i2t_attribute_scores=i2t_attribute_scores,
        t2i_attribute_scores=t2i_attribute_scores,
        attribute_coverage=coverage,
        attribute_cache=attribute_cache,
        bundle_seconds=round(time.perf_counter() - start, 3),
        peak_allocated_mib=e5_bundle.peak_allocated_mib,
        peak_reserved_mib=e5_bundle.peak_reserved_mib,
    )


def fuse_attribute_scores(
    e5_scores: np.ndarray,
    attribute_scores: np.ndarray,
    attribute_weight: float,
) -> np.ndarray:
    if e5_scores.shape != attribute_scores.shape:
        raise ValueError("E5 and attribute score arrays must match")
    if not np.isfinite(attribute_weight) or attribute_weight < 0:
        raise ValueError("attribute weight must be finite and non-negative")
    return (
        _zscore_rows(e5_scores)
        + float(attribute_weight) * _zscore_rows(attribute_scores)
    )


def _zscore_rows(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32)
    centered = values - values.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return centered / np.maximum(scale, eps)


def metrics_from_e6_bundle(
    bundle: E6ScoreBundle,
    attribute_weight: float,
) -> Dict[str, Any]:
    i2t_fused = fuse_attribute_scores(
        bundle.i2t_e5_scores,
        bundle.i2t_attribute_scores,
        attribute_weight,
    )
    t2i_fused = fuse_attribute_scores(
        bundle.t2i_e5_scores,
        bundle.t2i_attribute_scores,
        attribute_weight,
    )
    i2t_ranks = _candidate_reranked_ranks(
        i2t_fused,
        bundle.e5_bundle.i2t.positive_mask,
        bundle.e5_bundle.baseline_ranks["i2t_ranks"],
    )
    t2i_ranks = _candidate_reranked_ranks(
        t2i_fused,
        bundle.e5_bundle.t2i.positive_mask,
        bundle.e5_bundle.baseline_ranks["t2i_ranks"],
    )
    return {
        "count": bundle.e5_bundle.baseline_metrics["count"],
        "text_to_image": _rank_summary(t2i_ranks),
        "image_to_text": _rank_summary(i2t_ranks),
    }


def select_e6_attribute_weight(
    seeds: Iterable[int] = E5_SEEDS,
    weights: Iterable[float] = DEFAULT_ATTRIBUTE_WEIGHTS,
    batch_rows: int = 8192,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    seed_list = tuple(int(seed) for seed in seeds)
    weight_list = _normalize_weights(weights)
    bundles = {
        seed: build_e6_score_bundle(
            "valid",
            E6_CHECKPOINTS[seed],
            batch_rows=batch_rows,
        )
        for seed in seed_list
    }
    candidates: List[Dict[str, Any]] = []
    for weight in weight_list:
        seed_metrics = {}
        macro_values = []
        for seed in seed_list:
            metrics = metrics_from_e6_bundle(bundles[seed], weight)
            macro = macro_recall(metrics)
            macro_values.append(macro)
            seed_metrics[str(seed)] = {
                "macro_recall": round(macro, 4),
                "metrics": metrics,
            }
        candidates.append(
            {
                "attribute_weight": weight,
                "mean_macro_recall": round(float(np.mean(macro_values)), 4),
                "seeds": seed_metrics,
            }
        )
    selected = max(
        candidates,
        key=lambda item: (
            item["mean_macro_recall"],
            -item["attribute_weight"],
        ),
    )
    pure_e5 = next(
        candidate for candidate in candidates if candidate["attribute_weight"] == 0.0
    )
    result = {
        "experiment": "E6-attribute-weight-selection",
        "selection_split": "valid",
        "selection_metric": (
            "mean over seeds of bidirectional R@1/R@5/R@10 macro recall"
        ),
        "weight_grid": list(weight_list),
        "selected": selected,
        "mean_delta_vs_pure_e5": round(
            selected["mean_macro_recall"] - pure_e5["mean_macro_recall"],
            4,
        ),
        "candidates": candidates,
        "attribute_coverage": {
            str(seed): bundles[seed].attribute_coverage
            for seed in seed_list
        },
        "checkpoints": {
            str(seed): {
                "path": _relative_path(E6_CHECKPOINTS[seed]),
                "sha256": _sha256_file(E6_CHECKPOINTS[seed]),
                "bundle_seconds": bundles[seed].bundle_seconds,
                "peak_allocated_mib": bundles[seed].peak_allocated_mib,
                "peak_reserved_mib": bundles[seed].peak_reserved_mib,
            }
            for seed in seed_list
        },
    }
    destination = output_path or E6_RESULTS_ROOT / "E6_selection.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def evaluate_e6_split(
    split: str,
    seed: int,
    attribute_weight: float,
    batch_rows: int = 8192,
    output_path: Path | None = None,
    checkpoint: Path | None = None,
) -> Dict[str, Any]:
    checkpoint_path = checkpoint or E6_CHECKPOINTS[seed]
    start = time.perf_counter()
    bundle = build_e6_score_bundle(
        split=split,
        checkpoint=checkpoint_path,
        batch_rows=batch_rows,
    )
    pure_e5 = metrics_from_fusion_bundle(bundle.e5_bundle, 0.20)
    fused = metrics_from_e6_bundle(bundle, attribute_weight)
    official_baseline_path = E6_RESULTS_ROOT / f"E1_{split}_metrics.json"
    if official_baseline_path.is_file():
        baseline = json.loads(
            official_baseline_path.read_text(encoding="utf-8")
        )["metrics"]
        comparison_reference = "E1 official metrics"
    else:
        baseline = bundle.e5_bundle.baseline_metrics
        comparison_reference = "E1 metrics recomputed from cached features"
    result = {
        "experiment": "E6-attribute-structured-text-fusion",
        "split": split,
        "seed": seed,
        "checkpoint": _relative_path(checkpoint_path),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "attribute_cache": _relative_path(bundle.attribute_cache),
        "attribute_coverage": bundle.attribute_coverage,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),
        "fusion": {
            "method": "E5 plus structured-attribute residual",
            "formula": "z(E5) + beta * z(attribute_text_image_similarity)",
            "e5_residual_weight": 0.20,
            "attribute_weight": attribute_weight,
        },
        "top50_recall": {
            "text_to_image": bundle.e5_bundle.t2i.recall_at_k,
            "image_to_text": bundle.e5_bundle.i2t.recall_at_k,
        },
        "baseline": baseline,
        "comparison_reference": comparison_reference,
        "pure_e5": pure_e5,
        "reranked": fused,
        "delta_vs_E1": _metric_delta(fused, baseline),
        "delta_vs_E5": _metric_delta(fused, pure_e5),
        "bundle_seconds": bundle.bundle_seconds,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "peak_allocated_mib": bundle.peak_allocated_mib,
        "peak_reserved_mib": bundle.peak_reserved_mib,
    }
    destination = output_path or E6_RESULTS_ROOT / f"E6_{split}_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
