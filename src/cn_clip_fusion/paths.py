from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "datasets" / "Flickr30k-CN"
PROCESSED_ROOT = DATASET_ROOT / "processed"
LMDB_ROOT = PROCESSED_ROOT / "lmdb"
VENDOR_ROOT = PROJECT_ROOT / "code" / "vendor" / "Chinese-CLIP"
WEIGHTS_ROOT = PROJECT_ROOT / "pretrained_weights" / "chinese-clip-vit-b16"
CLIP_WEIGHT = WEIGHTS_ROOT / "clip_cn_vit-b-16.pt"
EXAMPLE_IMAGE = VENDOR_ROOT / "examples" / "pokemon.jpeg"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
