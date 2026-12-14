from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e2 import train_reranker  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the E2 BCE reranker")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "E2" / "bce",
    )
    parser.add_argument("--batch-images", type=int, default=128)
    parser.add_argument("--negatives-per-positive", type=int, default=10)
    parser.add_argument("--max-epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--positive-weight", type=float, default=5.0)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = train_reranker(
        output_dir=args.output_dir,
        batch_images=args.batch_images,
        negatives_per_positive=args.negatives_per_positive,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        positive_weight=args.positive_weight,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        seed=args.seed,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
