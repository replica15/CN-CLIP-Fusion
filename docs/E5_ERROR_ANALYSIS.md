# E5 Test Rank-Change Analysis

## Scope

This analysis uses the fixed primary E5 configuration:

- Seed: 42
- Base reranker: E4 hard-negative checkpoint
- E5 residual weight: 0.20
- Split: test
- Parameter selection: none during this analysis

The test set had already been evaluated after validation-only model and weight
selection. This report explains where ranks changed; it does not tune any value.

## Comparison against E1

| Direction | Queries | Improved | Unchanged | Worsened | Top-1 corrected | Top-1 regressed | Mean rank delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text-to-image | 5,000 | 746 | 3,789 | 465 | 323 | 163 | -0.1840 |
| Image-to-text | 1,000 | 79 | 872 | 49 | 48 | 28 | -0.0590 |

Negative rank delta is better. Both directions improve more queries than they
regress, and content-level Top-1 corrections exceed regressions.

## Comparison against E4

| Direction | Queries | Improved | Unchanged | Worsened | Top-1 corrected | Top-1 regressed | Mean rank delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text-to-image | 5,000 | 289 | 4,518 | 193 | 66 | 42 | -0.0426 |
| Image-to-text | 1,000 | 26 | 952 | 22 | 8 | 10 | -0.0070 |

The seed-42 image-to-text result has two more Top-1 regressions than corrections,
which matches its seed-42 R@1 decrease from 88.20 to 88.00. The three-seed E5
mean is still positive for image-to-text because seeds 43 and 44 improve.

This is an important limitation: E5 is more consistently beneficial for
text-to-image than for image-to-text.

## Example selection

Examples in the JSON are selected by the first query IDs matching each category.
They are not selected by visual appeal or by choosing the largest improvement.
Available categories:

- Top-1 corrected
- Top-1 regressed
- First improved query

The JSON includes query IDs, positive candidate IDs, E1/E5 ranks, rank deltas and
query text for text-to-image cases.

## Output

- Full analysis: `docs/results/E5_error_analysis.json`
- Reproduction command:

```powershell
..venvScriptspython.exe scriptsanalyze_e5_errors.py
```

The analysis loaded the fixed test bundle in 3.040 seconds and peaked at 152.0 MiB
allocated / 166.0 MiB reserved.

## Git

- Fixed-model rank analysis implementation: `b888342`.
- Closeout report and evidence: `8a40f3e`.
