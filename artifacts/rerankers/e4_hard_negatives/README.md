# E4 Rank-Biased Hard-Negative Reranker

- Input: 2,048-dimensional pair features
- Architecture: gated two-layer MLP, hidden size 512
- Initialization: E3 seed-42 final checkpoint
- Training: 10 epochs, 1,400 steps, 1,024 groups per step
- Sampling: all positives + 16 hardest negatives + 8 uniform controls
- Trainable parameters: 2,098,689

## Packaged checkpoints

| File | Seed | Selected step | Size | SHA-256 |
|---|---:|---:|---:|---|
| `final.pt` | 42 | 600 | 8,397,527 bytes | `35f26ec2f4fcec68f35efaca9c4429e332e37161aeff7b91886c08810dbd0caa` |
| `seed_43.pt` | 43 | 1,300 | 8,397,527 bytes | `75dcccf93c98391dcf9a33271ee01ad7414c2bbedf90b45d321f8e3777618429` |
| `seed_44.pt` | 44 | 200 | 8,397,527 bytes | `d18ee922d02f8ffddd582fac155dcff20f1fab06e35073a56659bccacbb9cabc` |

Evaluation still scores all 50 candidates. The hard-negative subset is used only
during training.

Implementation commit: `c41f359`.

Packaged checkpoint and result commit: `d42d7bd`.
