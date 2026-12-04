from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e4 import E3_INIT_CHECKPOINT, train_e4  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train E4 with rank-biased hard-negative sampling"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "E4" / "seed_42",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=E3_INIT_CHECKPOINT,
    )
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--hard-negatives", type=int, default=16)
    parser.add_argument("--random-negatives", type=int, default=8)
    parser.add_argument("--batch-groups", type=int, default=1024)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = train_e4(
        output_dir=args.output_dir,
        init_checkpoint=args.init_checkpoint,
        temperature=args.temperature,
        hard_negative_count=args.hard_negatives,
        random_negative_count=args.random_negatives,
        batch_groups=args.batch_groups,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        seed=args.seed,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
