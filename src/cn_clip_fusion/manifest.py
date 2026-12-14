import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import lmdb

from .paths import (
    CLIP_WEIGHT,
    DATASET_ROOT,
    LMDB_ROOT,
    PROCESSED_ROOT,
    PROJECT_ROOT,
    VENDOR_ROOT,
    WEIGHTS_ROOT,
)

SPLITS = ("train", "valid", "test")
DATASET_FILES = (
    "train_imgs.tsv",
    "train_texts.jsonl",
    "valid_imgs.tsv",
    "valid_texts.jsonl",
    "test_imgs.tsv",
    "test_texts.jsonl",
)
EXPECTED = {
    "dataset_zip": {
        "path": "datasets/Flickr30k-CN/downloads/Flickr30k-CN.zip",
        "size": 2506410265,
        "sha256": "9980372e81437eaed30dd7145c886fe3a50e537345d4ca44cebf8ab9febb1ee0",
    },
    "code_archive": {
        "path": "code/vendor/Chinese-CLIP-master.zip",
        "size": 2780487,
        "sha256": "bbb9a2d84248b6a30b6119fcaabf71926bb233a967c332fa126b507aced549c8",
    },
    "clip_weight": {
        "path": "pretrained_weights/chinese-clip-vit-b16/clip_cn_vit-b-16.pt",
        "size": 753196934,
        "sha256": "5997ef32c50de18f3ac06eb5d746c324a639053c3bed8f2986f97ebb22b2ecde",
    },
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size": stat.st_size,
    }


def _read_count(txn: lmdb.Transaction, key: bytes) -> int:
    value = txn.get(key)
    if value is None:
        raise KeyError(f"LMDB key not found: {key!r}")
    return int(value.tobytes().decode("utf-8"))


def lmdb_split_summary(split: str) -> Dict[str, Any]:
    split_root = LMDB_ROOT / split
    pairs_path = split_root / "pairs"
    imgs_path = split_root / "imgs"
    if not pairs_path.is_dir() or not imgs_path.is_dir():
        raise FileNotFoundError(f"Missing LMDB directory for split {split}")

    with lmdb.open(
        str(pairs_path),
        readonly=True,
        create=False,
        lock=False,
        readahead=False,
        meminit=False,
    ) as env_pairs, lmdb.open(
        str(imgs_path),
        readonly=True,
        create=False,
        lock=False,
        readahead=False,
        meminit=False,
    ) as env_imgs:
        with env_pairs.begin(write=False, buffers=True) as txn_pairs, env_imgs.begin(
            write=False, buffers=True
        ) as txn_imgs:
            num_samples = _read_count(txn_pairs, b"num_samples")
            num_images = _read_count(txn_imgs, b"num_images")
            first_pair = txn_pairs.get(b"0")
            if first_pair is None:
                raise KeyError(f"No sample 0 in {pairs_path}")
            image_id, text_id, raw_text = pickle.loads(first_pair.tobytes())
            first_image = txn_imgs.get(str(image_id).encode("utf-8"))
            if first_image is None:
                raise KeyError(f"Image id {image_id} missing from {imgs_path}")

    return {
        "split": split,
        "num_samples": num_samples,
        "num_images": num_images,
        "first_sample": {
            "image_id": image_id,
            "text_id": text_id,
            "text": raw_text,
            "image_payload_bytes": len(first_image),
        },
    }


def dataset_files_manifest() -> Iterable[Dict[str, Any]]:
    for name in DATASET_FILES:
        yield file_record(PROCESSED_ROOT / name)
    for split in SPLITS:
        for part in ("pairs", "imgs"):
            for name in ("data.mdb", "lock.mdb"):
                path = LMDB_ROOT / split / part / name
                yield file_record(path)


def verify_expected_assets(include_hashes: bool = True) -> Dict[str, Any]:
    results = {}
    for name, expected in EXPECTED.items():
        path = PROJECT_ROOT / expected["path"]
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path) if include_hashes else None
        ok = actual_size == expected["size"] and (
            actual_hash is None or actual_hash == expected["sha256"]
        )
        results[name] = {
            "path": expected["path"],
            "expected_size": expected["size"],
            "actual_size": actual_size,
            "expected_sha256": expected["sha256"],
            "actual_sha256": actual_hash,
            "ok": ok,
        }
    return results


def build_manifest(include_hashes: bool = True) -> Dict[str, Any]:
    files = list(dataset_files_manifest())
    return {
        "project": "CN-CLIP-Fusion",
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(DATASET_ROOT),
        "vendor_root": str(VENDOR_ROOT),
        "weight_path": str(CLIP_WEIGHT),
        "expected_assets": verify_expected_assets(include_hashes=include_hashes),
        "splits": [lmdb_split_summary(split) for split in SPLITS],
        "dataset_file_count": len(files),
        "dataset_bytes": sum(item["size"] for item in files),
        "dataset_files": files,
        "weights_directory": str(WEIGHTS_ROOT),
    }


def write_manifest(path: Path, include_hashes: bool = True) -> Dict[str, Any]:
    manifest = build_manifest(include_hashes=include_hashes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
