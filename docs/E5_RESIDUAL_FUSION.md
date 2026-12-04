# E5 Residual Fusion

## Position

All commands run from:

`D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`

E5 reuses the fixed E1 dual-tower scores and the selected E4 rerankers. It does not
train a new neural network.

## Motivation

E2 and E3 showed that replacing the dual-tower ranking entirely can lose useful
information. E5 tests a controlled residual correction:

```text
fused = z(E4_reranker_logits) + lambda * z(E1_Top50_similarity)
```

Each Top-50 list is normalized independently across its 50 candidates. This puts
the reranker logits and E1 cosine similarities on a comparable per-query scale
without changing candidate coverage.

The validation grid is:

```text
lambda in {0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00}
```

`lambda=0` is exactly pure E4 ordering. The same lambda is used for text-to-image
and image-to-text retrieval and for all three E4 seeds.

## Selection protocol

1. Load the fixed E4 checkpoints for seeds 42, 43 and 44.
2. Score the validation Top-50 lists once per checkpoint and direction.
3. Evaluate every lambda on validation only.
4. Maximize the mean, over seeds, of the bidirectional R@1/R@5/R@10 macro recall.
5. Write the selected lambda and the complete validation curve.
6. Only then evaluate the fixed lambda on test.

The selected weight is **0.20**.

## Commands

```powershell
..venvScriptspython.exe scriptsselect_e5_residual.py

..venvScriptspython.exe scriptsevaluate_e5.py ^
  --seed 42 --weight 0.20 --splits valid,test ^
  --output-dir docsesults --prefix E5

..venvScriptspython.exe scriptsevaluate_e5.py ^
  --seed 43 --weight 0.20 --splits valid,test ^
  --output-dir docsesultsseeds --prefix E5_seed43

..venvScriptspython.exe scriptsevaluate_e5.py ^
  --seed 44 --weight 0.20 --splits valid,test ^
  --output-dir docsesultsseeds --prefix E5_seed44

..venvScriptspython.exe scriptssummarize_e5_seeds.py
```

## Status

- [x] Implement per-query z-score normalization.
- [x] Implement additive E1-prior residual fusion.
- [x] Add focused fusion tests.
- [x] Select the weight using validation data only.
- [x] Evaluate the fixed weight for all three seeds.
- [x] Generate single-seed and multiseed summaries.
- [x] Package the textual fusion configuration.
- [x] Re-select on a fine grid and run leave-one-seed-out stability checks.

## Validation selection

| Residual weight | Three-seed valid macro recall |
|---:|---:|
| 0.00 | 88.1456 |
| 0.05 | 88.2089 |
| 0.10 | 88.2267 |
| **0.20** | **88.3211** |
| 0.30 | 88.2589 |
| 0.50 | 88.2111 |
| 0.75 | 88.0944 |
| 1.00 | 87.9600 |

The selected weight improves validation macro recall by **+0.1755** over pure
E4. Every seed improves at `lambda=0.20`.

## Seed-42 results

Validation:

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E4 | 65.64 | 87.84 | 93.40 | 86.00 | 97.10 | 99.10 |
| E5 | 66.08 | 88.06 | 93.58 | 86.30 | 97.20 | 99.10 |
| Delta | +0.44 | +0.22 | +0.18 | +0.30 | +0.10 | 0.00 |

Test:

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E4 | 72.30 | 91.68 | 95.78 | 88.20 | 98.20 | 98.90 |
| E5 | 72.78 | 91.86 | 95.84 | 88.00 | 98.10 | 98.90 |
| Delta | +0.48 | +0.18 | +0.06 | -0.20 | -0.10 | 0.00 |

The seed-42 result favors the residual prior strongly for text-to-image but does
not improve image-to-text R@1/R@5. The multiseed decision therefore uses all three
seeds rather than this single run.

## Multiseed test result

| Metric | Pure E4 | E5 | E5 95% CI | Paired delta vs E4 | Delta 95% CI |
|---|---:|---:|---:|---:|---:|
| T2I R@1 | 72.3400 | 72.7733 | [72.6483, 72.8984] | +0.4333 | [0.1883, 0.6784] |
| I2T R@1 | 88.0000 | 88.1667 | [87.7872, 88.5461] | +0.1667 | [-0.7057, 1.0391] |
| T2I MRR | 80.8559 | 81.1892 | [81.1474, 81.2310] | +0.3333 | [0.1760, 0.4906] |
| I2T MRR | 92.2909 | 92.4239 | [92.2532, 92.5946] | +0.1330 | [-0.3148, 0.5808] |
| Macro recall | 90.7778 | 90.9122 | [90.8914, 90.9331] | +0.1344 | [-0.0102, 0.2791] |

The text-to-image R@1 and MRR gains against E4 are statistically separated from
zero with the available three seeds. Image-to-text R@1 and the overall macro
delta still have confidence intervals that cross zero.

Image-to-text R@10 has a three-seed mean of 98.9333, which is slightly below E1's
99.10. E5 should not be described as uniformly improving every metric over every
prior stage.

## Refinement stability

A second validation-only refinement used the fine grid:

```text
0.025 step through 0.30, plus 0.35, 0.40 and 0.50
```

The global optimum remained `lambda=0.20`. Three leave-one-seed-out selections
also chose 0.20 every time. Direction-specific tuning selected 0.35 for
text-to-image and 0.20 for image-to-text, but its estimated validation gain over
the shared weight was only +0.0078 macro recall. That gain is below the practical
selection threshold, so the simpler shared weight remains authoritative.

Full formulas, data flow, interfaces, result schema, failure modes and stability
evidence are in `docs/E5_HANDOFF.md`.

## Resources

- No model training.
- Peak evaluation allocation: 152.0 MiB.
- Peak evaluation reservation: 166.0 MiB.
- Warm/cold validation bundle times: 1.42-4.39 seconds per checkpoint.
- Per-split test bundle times: 1.23-1.38 seconds per checkpoint.

## Artifacts

- Fine-grid selection: `docs/results/E5_refinement_selection.json`
- Stability analysis: `docs/results/E5_refinement_analysis.json`
- Detailed implementation handoff: `docs/E5_HANDOFF.md`
- Test rank-change analysis: `docs/E5_ERROR_ANALYSIS.md`
- Raw rank-change data: `docs/results/E5_error_analysis.json`

- Weight selection and full validation curve: `docs/results/E5_selection.json`
- Single-seed summary: `docs/results/E5_summary.json`
- Multiseed summary: `docs/results/E5_multiseed_summary.json`
- Per-seed results: `docs/results/seeds/E5_seed*_{valid,test}_metrics.json`
- Fusion configuration: `artifacts/fusion/e5_residual/config.json`

Detailed seed statistics are in `docs/E5_REPLICATION.md`.

## Git

- E5 implementation, scripts and tests: `859262b`.
- E5 results, migration and handoff documentation: `82202e0`.

## E5 refinement Git

- Fine-grid stability script: `7d62a54`.
- Refinement results and detailed handoff: `a5d0a07`.
