from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cn_clip_fusion.e3 import train_listwise  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the E3 listwise reranker")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "E3" / "tau_007",
    )
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--batch-groups", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=100)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = train_listwise(
        output_dir=args.output_dir,
        temperature=args.temperature,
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
