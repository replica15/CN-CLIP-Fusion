# E4 Rank-Biased Hard-Negative Reranker

## Position

All commands run from:

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

E4 keeps the E3 architecture, pair features, Top-50 candidate caches and
explicit bidirectional queries. The intended change is the negative-selection
policy during listwise training.

## Change from E3

For a query group `L` with positive set `P`:

1. Keep every positive candidate.
2. Rank negative logits from the current model after detaching them from the
   gradient graph.
3. Select the 16 hardest negatives.
4. Select 8 additional negatives uniformly from the remaining negatives as
   random controls.
5. Apply the existing listwise softmax loss to
   `P union hardest_16 union random_8`.

The selection mask uses detached current-model scores, so the sampling rule has
no direct gradient. Evaluation still scores all 50 candidates; no candidates
are dropped at inference time.

This design tests whether spending more of each optimization step on current
top-ranked mistakes improves the E3 ranking without fully discarding ordinary
negatives.

## Initialization and training

E4 warm-starts from the fixed E3 seed-42 checkpoint:

`artifacts/rerankers/e3_listwise/final.pt`

It does not modify the E1 encoder, pair-feature definition or candidate pools.

| Item | Value |
|---|---:|
| Temperature | 0.10 |
| Hard negatives per group | 16 |
| Uniform control negatives | 8 |
| Candidate depth | 50 |
| Batch groups | 1,024 |
| Epochs | 10 |
| Steps | 1,400 |
| Learning rate | 0.0002 |
| Warmup | 50 steps |
| Trainable parameters | 2,098,689 |

Training resources by seed:

| Seed | Steps | Seconds | Peak allocated | Peak reserved |
|---:|---:|---:|---:|---:|
| 42 | 1,400 | 360.311 | 1,059.5 MiB | 1,148.0 MiB |
| 43 | 1,400 | 341.347 | 1,059.5 MiB | 1,148.0 MiB |
| 44 | 1,400 | 339.008 | 1,059.5 MiB | 1,148.0 MiB |

Evaluation peak allocation was 152.0 MiB. All runs remain far below the 8 GB
GPU limit.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\train_e4.py `
  --output-dir experiments\E4\seed_42 `
  --seed 42 --max-epochs 10

.\.venv\Scripts\python.exe scripts\select_e4_checkpoint.py `
  --run-dirs experiments\E4\seed_42

.\.venv\Scripts\python.exe scripts\evaluate_e4.py `
  --checkpoint experiments\E4\seed_42\checkpoints\step_000600.pt `
  --splits valid,test
```

Seeds 43 and 44 use the same command with only `--seed` and `--output-dir`
changed. `scripts/summarize_e4_seeds.py` rebuilds both structured summaries and
the paired confidence intervals.

## Status

- [x] Implement rank-biased hard-negative candidate selection.
- [x] Keep all positives and add uniform control negatives.
- [x] Add focused tests for hard-negative selection and finite multi-positive
  loss.
- [x] Train seeds 42, 43 and 44 with one fixed configuration.
- [x] Select each checkpoint only on validation data.
- [x] Evaluate each fixed checkpoint on valid and test.
- [x] Package all three selected checkpoints.
- [x] Generate single-seed and multiseed structured summaries.

## Seed-42 results

Selected checkpoint: step 600, selected by validation macro mean recall.

Validation:

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E3 | 65.50 | 87.52 | 93.24 | 84.90 | 97.00 | 98.60 |
| E4 | 65.64 | 87.84 | 93.40 | 86.00 | 97.10 | 99.10 |
| Delta | +0.14 | +0.32 | +0.16 | +1.10 | +0.10 | +0.50 |

Test:

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E3 | 72.16 | 91.56 | 95.62 | 87.30 | 97.80 | 99.10 |
| E4 | 72.30 | 91.68 | 95.78 | 88.20 | 98.20 | 98.90 |
| Delta | +0.14 | +0.12 | +0.16 | +0.90 | +0.40 | -0.20 |

E4 improves five of the six seed-42 test R@K metrics. Image-to-text R@10 is
0.20 points lower, so the result is not a uniform six-metric improvement.

MRR also rises on test:

| Direction | E3 | E4 | Delta |
|---|---:|---:|---:|
| Text-to-image | 80.7288 | 80.8290 | +0.1002 |
| Image-to-text | 91.7682 | 92.4259 | +0.6577 |

## Multiseed result

The 3-seed test means are:

| Metric | E1 | E4 mean | E4 95% CI | Paired delta vs E3 | Delta 95% CI |
|---|---:|---:|---:|---:|---:|
| T2I R@1 | 69.58 | 72.3400 | [72.2086, 72.4714] | +0.2867 | [-0.5226, 1.0960] |
| I2T R@1 | 86.00 | 88.0000 | [87.5032, 88.4968] | +0.5333 | [-0.3391, 1.4057] |
| T2I MRR | 79.0425 | 80.8559 | [80.7400, 80.9718] | +0.1739 | [-0.3824, 0.7302] |
| I2T MRR | 90.9545 | 92.2909 | [91.9980, 92.5837] | +0.4296 | [-0.1709, 1.0302] |
| Macro recall | 89.86 | 90.7778 | [90.6352, 90.9203] | +0.2556 | [-0.2910, 0.8021] |

All three seeds are positive over E3 on both R@1 metrics and macro recall.
However, the paired 95% t intervals against E3 cross zero because only three
seeds are available and the E3-to-E4 differences are small. The defensible
conclusion is:

- E4 retains a clear improvement over E1.
- E4 shows a consistent positive point-estimate signal over E3.
- E4 has not established a statistically conclusive advantage over E3 with
  three seeds.

## Artifacts

- Single-seed summary: `docs/results/E4_summary.json`
- Multiseed summary: `docs/results/E4_multiseed_summary.json`
- Validation selection: `docs/results/E4_selection.json`
- Validation metrics: `docs/results/E4_valid_metrics.json`
- Test metrics: `docs/results/E4_test_metrics.json`
- Per-seed results: `docs/results/seeds/E4_seed*_{valid,test,selection}.json`
- Checkpoint selection details: `docs/results/checkpoints/E4_valid_*.json`
- Packaged checkpoints: `artifacts/rerankers/e4_hard_negatives/`

Detailed seed statistics and checkpoint choices are in
`docs/E4_REPLICATION.md`.

## Git

- E4 implementation, CLIs, tests and aggregation script: `c41f359`.
- E4 results, checkpoints and handoff documentation: `d42d7bd`.
