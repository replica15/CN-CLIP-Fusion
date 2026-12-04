# E4 Multiseed Replication

## Purpose

The seed-42 E4 experiment showed higher retrieval metrics than E3. This
replication holds the selected configuration fixed and changes only the random
seed, checking whether the direction of the E4-E3 difference survives seed
variation.

## Fixed configuration

| Item | Value |
|---|---:|
| Initialization | E3 seed-42 final checkpoint |
| Temperature | 0.10 |
| Hard negatives per group | 16 |
| Uniform control negatives | 8 |
| Candidate depth | 50 |
| Batch groups | 1,024 |
| Epochs | 10 |
| Learning rate | 0.0002 |
| Warmup | 50 steps |

The E1 encoder, Top-50 candidate caches, model architecture and validation
selection metric are unchanged. No test result was used to select a checkpoint
or change a hyperparameter.

## Selected checkpoints

| Seed | Selected step | Validation macro recall |
|---:|---:|---:|
| 42 | 600 | 88.1800 |
| 43 | 1,300 | 88.1033 |
| 44 | 200 | 88.1533 |

Each valid score is measured on the full Top-50 reranking evaluation. Selection
uses the mean of text-to-image and image-to-text R@1/R@5/R@10.

## Test R@1 by seed

| Seed | E3 T2I | E4 T2I | Delta | E3 I2T | E4 I2T | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.16 | 72.30 | +0.14 | 87.30 | 88.20 | +0.90 |
| 43 | 72.26 | 72.32 | +0.06 | 87.80 | 88.00 | +0.20 |
| 44 | 71.74 | 72.40 | +0.66 | 87.30 | 87.80 | +0.50 |

All six seed-direction comparisons improve over E3.

## Test aggregate

| Metric | E1 | E4 mean | Sample std | E4 95% CI | Paired delta vs E3 | Delta 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| T2I R@1 | 69.58 | 72.3400 | 0.0529 | [72.2086, 72.4714] | +0.2867 | [-0.5226, 1.0960] |
| I2T R@1 | 86.00 | 88.0000 | 0.2000 | [87.5032, 88.4968] | +0.5333 | [-0.3391, 1.4057] |
| T2I R@5 | 91.48 | 91.6333 | 0.0808 | [91.4325, 91.8341] | +0.0400 | [-0.1877, 0.2677] |
| I2T R@5 | 97.60 | 98.1000 | 0.1000 | [97.8516, 98.3484] | +0.5667 | [-0.8459, 1.9792] |
| T2I R@10 | 95.44 | 95.7600 | 0.0436 | [95.6739, 95.8461] | +0.1400 | [-0.1858, 0.4658] |
| I2T R@10 | 99.10 | 98.8333 | 0.0577 | [98.6899, 98.9768] | -0.0333 | [-0.7504, 0.6838] |
| T2I MRR | 79.0425 | 80.8559 | 0.0819 | [80.7400, 80.9718] | +0.1739 | [-0.3824, 0.7302] |
| I2T MRR | 90.9545 | 92.2909 | 0.2069 | [91.9980, 92.5837] | +0.4296 | [-0.1709, 1.0302] |
| Macro recall | 89.86 | 90.7778 | 0.0574 | [90.6352, 90.9203] | +0.2556 | [-0.2910, 0.8021] |

The E4 intervals remain above the E1 R@1 baselines. The paired E4-minus-E3
intervals cross zero for both R@1 metrics and the macro score. With only three
seeds, E4 therefore provides a consistent positive point-estimate signal over
E3, not a statistically conclusive difference.

## Validation aggregate

| Metric | E1 | E4 mean | Paired delta vs E3 | Delta 95% CI |
|---|---:|---:|---:|---:|
| T2I R@1 | 62.72 | 65.7067 | +0.3600 | [-0.1191, 0.8391] |
| I2T R@1 | 82.40 | 85.7000 | +1.2333 | [-0.0414, 2.5081] |
| Macro recall | 86.36 | 88.1456 | +0.4156 | [0.1835, 0.6476] |

The validation macro-recall paired interval excludes zero. The test R@1
intervals remain wider, which limits how strongly the relative E4-E3 gain can be
stated.

## Stability limitations

- Only three seeds are available; the t interval uses two degrees of freedom.
- E4 improves all seed-direction R@1 values over E3, but the paired intervals
  cross zero.
- Image-to-text R@10 is slightly lower in the three-seed mean than E3.
- Selected checkpoints vary from step 200 to step 1,300, so validation
  trajectories are seed-dependent even under the fixed training configuration.

## Artifacts

- Structured aggregate: `docs/results/E4_multiseed_summary.json`
- Per-seed selection: `docs/results/seeds/E4_seed*_selection.json`
- Per-seed validation: `docs/results/seeds/E4_seed*_valid.json`
- Per-seed test: `docs/results/seeds/E4_seed*_test.json`
- Packaged checkpoints: `artifacts/rerankers/e4_hard_negatives/`

## Git

- Fixed E4 training and multiseed aggregation code: `c41f359`.
- Seed results, checkpoints and this replication report: `d42d7bd`.
