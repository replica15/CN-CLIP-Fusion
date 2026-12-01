# E3 Multi-Seed Replication

## Purpose

The single-seed E3 experiment showed a positive but not yet statistically
characterized gain. This replication holds the selected configuration fixed and
changes only the random seed.

## Fixed configuration

- Temperature: 0.10
- Reranker: gated two-layer MLP, hidden size 512
- Input: 2,048-dimensional pair features
- Batch groups: 1,024
- Epochs: 20
- Learning rate: 0.001
- Warmup: 100 steps
- Existing seed-42 run: `experiments/E3/tau_010_long`
- New seed-43 run: `experiments/E3/seed_43`
- New seed-44 run: `experiments/E3/seed_44`

The candidate caches, model architecture, optimization settings and evaluation
splits are unchanged. Test results are not used to alter any hyperparameter.

## Report

The report will include mean, sample standard deviation and a t-based 95%
confidence interval over seeds 42, 43 and 44 for both validation and test metrics.

## Status

- [x] Seed 42 trained and evaluated.
- [x] Seed 43 trained and evaluated.
- [x] Seed 44 trained and evaluated.
- [x] Aggregate statistics written to `docs/results/E3_multiseed_summary.json`.
- [x] Seed 43/44 checkpoints and replication report committed in `4a9a141`.

## Test R@1 by seed

| Seed | T2I R@1 | I2T R@1 |
|---|---:|---:|
| 42 | 72.16 | 87.30 |
| 43 | 72.26 | 87.80 |
| 44 | 71.74 | 87.30 |

## Test aggregate

| Metric | E1 baseline | E3 mean | Sample std | E3 95% CI | Mean delta | Delta 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| T2I R@1 | 69.58 | 72.0533 | 0.2759 | [71.3679, 72.7388] | +2.4733 | [1.7879, 3.1588] |
| I2T R@1 | 86.00 | 87.4667 | 0.2887 | [86.7496, 88.1838] | +1.4667 | [0.7496, 2.1838] |
| T2I MRR | 79.0425 | 80.6820 | 0.1789 | [80.2376, 81.1264] | +1.6395 | [1.1951, 2.0839] |
| I2T MRR | 90.9545 | 91.8612 | 0.1740 | [91.4289, 92.2935] | +0.9067 | [0.4744, 1.3390] |

The 95% t intervals for both R@1 improvements exclude zero. The bidirectional
R@1/R@5/R@10 macro mean recall over seeds is 90.5222 on test versus 89.86 for E1
(mean delta +0.6622, 95% CI [0.0766, 1.2479]).

## Stability limitations

- Image-to-text R@5 and R@10 are not consistently above E1 across seeds.
- The confidence intervals use only three seeds and therefore remain wide.
- The strongest defensible claim is a robust R@1 and MRR improvement, not an
  improvement in every R@K metric.

## Validation aggregate

The bidirectional macro mean recall over validation is 87.7300 versus 86.36 for
E1 (mean delta +1.3700, 95% CI [1.1587, 1.5813]).
