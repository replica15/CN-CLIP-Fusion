# E5 Multiseed Replication

## Fixed configuration

- E4 checkpoints: seeds 42, 43 and 44
- Fusion: per-query z-score residual fusion
- Selected residual weight: 0.20
- Candidate depth: Top-50
- Validation selection metric: mean bidirectional R@1/R@5/R@10 macro recall
- Test use: only after the weight was fixed

## Test R@1 by seed

| Seed | E4 T2I | E5 T2I | Delta | E4 I2T | E5 I2T | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 72.30 | 72.78 | +0.48 | 88.20 | 88.00 | -0.20 |
| 43 | 72.32 | 72.82 | +0.50 | 88.00 | 88.20 | +0.20 |
| 44 | 72.40 | 72.72 | +0.32 | 87.80 | 88.30 | +0.50 |
| Mean | 72.3400 | 72.7733 | +0.4333 | 88.0000 | 88.1667 | +0.1667 |

Text-to-image improves for every seed. Image-to-text improves for two of three
seeds, with seed 42 decreasing by 0.20 points.

## Test aggregate

| Metric | E5 mean | Sample std | 95% CI | Paired delta vs E4 | Delta 95% CI |
|---|---:|---:|---:|---:|---:|
| T2I R@1 | 72.7733 | 0.0503 | [72.6483, 72.8984] | +0.4333 | [0.1883, 0.6784] |
| I2T R@1 | 88.1667 | 0.1528 | [87.7872, 88.5461] | +0.1667 | [-0.7057, 1.0391] |
| T2I R@5 | 91.7867 | 0.0702 | [91.6122, 91.9611] | +0.1533 | [0.0386, 0.2681] |
| I2T R@5 | 98.0333 | 0.1155 | [97.7465, 98.3202] | -0.0667 | [-0.2101, 0.0768] |
| T2I R@10 | 95.7800 | 0.0600 | [95.6310, 95.9290] | +0.0200 | [-0.0661, 0.1061] |
| I2T R@10 | 98.9333 | 0.0577 | [98.7899, 99.0768] | +0.1000 | [-0.1484, 0.3484] |
| T2I MRR | 81.1892 | 0.0168 | [81.1474, 81.2310] | +0.3333 | [0.1760, 0.4906] |
| I2T MRR | 92.4239 | 0.0687 | [92.2532, 92.5946] | +0.1330 | [-0.3148, 0.5808] |
| Macro recall | 90.9122 | 0.0084 | [90.8914, 90.9331] | +0.1344 | [-0.0102, 0.2791] |

## Validation

At the selected weight:

| Metric | E4 mean | E5 mean | Paired delta | Delta 95% CI |
|---|---:|---:|---:|---:|
| T2I R@1 | 65.7067 | 65.9267 | +0.2200 | [-0.2539, 0.6939] |
| I2T R@1 | 85.7000 | 86.2000 | +0.5000 | [-0.1572, 1.1572] |
| T2I MRR | 75.4955 | 75.7385 | +0.2430 | [0.0457, 0.4403] |
| I2T MRR | 90.6023 | 90.9342 | +0.3319 | [0.0337, 0.6300] |
| Macro recall | 88.1456 | 88.3211 | +0.1756 | [0.0870, 0.2641] |

The validation macro interval excludes zero, which motivated selecting 0.20.
Test uncertainty is larger, as expected.

## Fine-grid and selection stability

The fine validation grid selected 0.20 again. Leave-one-seed-out results:

| Held-out seed | Weight selected by other two seeds | Held-out macro recall |
|---:|---:|---:|
| 42 | 0.20 | 88.3867 |
| 43 | 0.20 | 88.2400 |
| 44 | 0.20 | 88.3367 |

Direction-specific peaks were 0.35 for text-to-image and 0.20 for image-to-text.
Their theoretical combined validation macro recall is 88.3289, only +0.0078 over
the shared 0.20 result. The extra direction parameter is therefore not adopted.

Detailed selection behavior and the complete fine-grid curve are in
`docs/E5_HANDOFF.md` and `docs/results/E5_refinement_analysis.json`.

## Limitations

- Only three seeds are available.
- Weight selection and subsequent test reporting use the same three models; the
  test set is protected, but the lambda estimate itself may be sensitive to seed
  composition.
- Image-to-text R@1 and MRR gains are not statistically conclusive.
- Image-to-text R@10 remains slightly below E1.
- The current writable checkout reuses read-only E0-E4 cache junctions from the
  archived project. The E5 code and outputs are local, but full cache portability
  still requires copying or regenerating those ignored experiment assets.

## Artifacts

- Fine-grid selection: `docs/results/E5_refinement_selection.json`
- Stability analysis: `docs/results/E5_refinement_analysis.json`
- Detailed handoff: `docs/E5_HANDOFF.md`

- Selection: `docs/results/E5_selection.json`
- Single-seed summary: `docs/results/E5_summary.json`
- Multiseed summary: `docs/results/E5_multiseed_summary.json`
- Fusion config: `artifacts/fusion/e5_residual/config.json`

## Git

- Fixed fusion implementation: `859262b`.
- Seed results, migration notes and this replication report: `82202e0`.

## E5 refinement Git

- Fine-grid stability script: `7d62a54`.
- Refinement results and detailed handoff: `a5d0a07`.
