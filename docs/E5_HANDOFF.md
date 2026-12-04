# E5 Implementation Handoff

Updated: 2026-12-04 12:07:25 +08:00

## Decision summary

- Current E5 fusion remains `z(E4) + 0.20 * z(E1)`.
- The shared weight is applied to both retrieval directions and all three seeds.
- The coarse and fine validation grids both select `lambda=0.20`.
- Every leave-one-seed-out fold also selects `lambda=0.20`.
- Direction-specific weights are not adopted. Their theoretical validation gain
  over the shared weight is only +0.0078 macro recall, below a meaningful
  experiment threshold.

## Notation

For a candidate group `L`:

- `r_i`: E4 reranker logit for candidate `i`.
- `b_i`: cached E1 Top-50 dual-tower similarity for candidate `i`.
- `mu_r, sigma_r`: mean and standard deviation of `r` within `L`.
- `mu_b, sigma_b`: mean and standard deviation of `b` within `L`.

The normalized scores are:

```text
z_r(i) = (r_i - mu_r) / max(sigma_r, 1e-6)
z_b(i) = (b_i - mu_b) / max(sigma_b, 1e-6)
```

The fused score is:

```text
s(i) = z_r(i) + lambda * z_b(i)
```

Candidates are sorted by descending `s(i)`. Retrieval ranks are recomputed from
the fused full Top-50 list. No candidate is added or removed by fusion.

## Why per-query normalization

E4 logits and E1 cosine similarities have different scales and query-dependent
variance. A global scalar blend would let one source dominate because of scale
rather than information. Per-query z-scoring preserves within-list ordering of
each source while equalizing its variance before the blend.

`lambda=0` is exactly pure E4 ordering because adding a constant or multiplying
by a positive constant does not change rank order.

## Data lineage

```text
Chinese-CLIP weights
  -> E1 text LoRA
  -> cached E1 image/text features
  -> E2 Top-50 candidate indices and E1 similarities
  -> E4 hard-negative reranker logits
  -> E5 per-query normalized residual fusion
  -> R@1/R@5/R@10/MRR
```

E5 performs no model training and changes no candidate-generation parameters.

## Code map

| Responsibility | File |
|---|---|
| Row-wise normalization and fusion | `src/cn_clip_fusion/e5.py` |
| Valid-only weight selection | `scripts/select_e5_residual.py` |
| Fixed-weight evaluation | `scripts/evaluate_e5.py` |
| Multiseed aggregation | `scripts/summarize_e5_seeds.py` |
| Fine-grid and stability analysis | `scripts/analyze_e5_stability.py` |
| Core fusion tests | `tests/test_e5_fusion.py` |

Important functions:

- `zscore_rows(scores, eps=1e-6)`
- `fuse_residual_scores(reranker_scores, baseline_scores, residual_weight)`
- `build_fusion_score_bundle(split, checkpoint, batch_rows=8192)`
- `metrics_from_fusion_bundle(bundle, residual_weight)`
- `select_e5_residual_weight(...)`
- `evaluate_e5_split(...)`

## Selection algorithm

```text
for each seed checkpoint:
    build valid score bundle once

for each candidate weight:
    for each seed:
        fuse scores
        compute bidirectional metrics
        compute six-metric macro recall
    average macro recall across seeds

selected_weight = argmax mean_macro_recall
write selection JSON
freeze selected_weight
evaluate valid/test
```

Tie behavior is deterministic: prefer the smaller residual weight. Test examples
were not inspected until the weight had been written to
`docs/results/E5_selection.json`.

## Fine-grid validation

The fine grid was evaluated only on validation:

```text
0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175,
0.20, 0.225, 0.25, 0.275, 0.30, 0.35, 0.40, 0.50
```

| Weight | Valid macro recall |
|---:|---:|
| 0.175 | 88.2811 |
| **0.200** | **88.3211** |
| 0.225 | 88.3011 |
| 0.250 | 88.2967 |
| 0.275 | 88.2856 |
| 0.350 | 88.2567 |

The neighborhood around 0.20 is smooth. There is no narrow one-point spike that
would suggest an accidental selection artifact.

## Stability checks

### Leave-one-seed-out

| Held-out seed | Weight selected by other two | Held-out macro recall |
|---:|---:|---:|
| 42 | 0.20 | 88.3867 |
| 43 | 0.20 | 88.2400 |
| 44 | 0.20 | 88.3367 |

### Direction-specific search

| Direction | Best fine-grid weight | Mean direction score |
|---|---:|---:|
| Text-to-image | 0.35 | 82.5244 |
| Image-to-text | 0.20 | 94.1333 |

Using both direction-specific peaks would estimate 88.3289 macro recall, only
+0.0078 over the shared 0.20 result. The extra parameter is not justified.

## Output contract

`E5_selection.json` and `E5_refinement_selection.json` contain:

- `selection_split`: always `valid`
- `selection_metric`
- `weight_grid`
- `selected`: selected weight, mean score and per-seed validation metrics
- `mean_delta_vs_pure_e4`
- `candidates`: complete weight/S seed metric curves
- `checkpoints`: relative path, SHA-256, timing and peak memory

`E5_refinement_analysis.json` adds:

- selection-file SHA-256
- fine-grid curve
- direction-specific optima
- direction-specific combined estimate
- leave-one-seed-out results
- near-peak plateau
- explicit decision to keep the shared weight

Per-seed evaluation JSON records:

- E1 baseline metrics
- pure E4 metrics
- fused E5 metrics
- deltas versus E1 and E4
- Top-50 recall
- checkpoint hash, relative cache paths, timing and peak memory

Fixed-model rank changes and representative error cases are in
`docs/E5_ERROR_ANALYSIS.md` and `docs/results/E5_error_analysis.json`.

## Reproduction commands

```powershell
..venvScriptspython.exe scriptsselect_e5_residual.py

..venvScriptspython.exe scriptsselect_e5_residual.py ^
  --weights 0,0.025,0.05,0.075,0.1,0.125,0.15,0.175,0.2,0.225,0.25,0.275,0.3,0.35,0.4,0.5 ^
  --output docsesultsE5_refinement_selection.json

..venvScriptspython.exe scriptsanalyze_e5_stability.py

..venvScriptspython.exe scriptsun_smoke_tests.py
```

## Validation invariants

The current implementation guarantees:

- Reranker and baseline score matrices have identical shape.
- Residual weight is finite and non-negative.
- Every Top-50 row is normalized independently.
- Constant-score rows safely produce zeros rather than division by zero.
- All candidates remain eligible at inference.
- The selection path reads validation data only.
- Checkpoints are hashed before reporting.
- E5 outputs use project-relative paths for caches and checkpoints.

## Known failure modes

1. Missing `experiments/E0/test_features.npz`: test image features are resolved via
   E1's test-cache fallback to E0.
2. Missing E1/E2 caches: fusion cannot reconstruct candidates; rerun E1/E2
   preparation rather than guessing.
3. Checkpoint architecture mismatch: `load_reranker` raises while loading the E4
   state dict. Use a checkpoint matching the gated 512-hidden pair reranker.
4. Broken migration junctions: the current checkout's `.venv`, processed data and
   E0-E4 caches depend on the archived E4 directory.
5. Absolute paths in older E1-E4 result JSON: do not copy those paths blindly;
   E5 records relative paths.
6. Statistical overclaim: I2T R@1 and overall macro intervals cross zero versus
   E4 with three seeds.

## Reusable next-step guardrails

If E5 is extended:

- Use `E5_selection.json` or a new validation-only selection file.
- Do not choose a new weight from test metrics.
- Prefer one shared weight unless a direction-specific gain exceeds seed noise.
- Add a leave-one-seed-out check for any new selected hyperparameter.
- Preserve pure E4 and E1-only controls in the same output file.
- Version new formulations separately rather than silently changing `lambda=0.20`.

## Git

- E5 implementation: `859262b`
- E5 results and migration handoff: `82202e0`
- E5 handoff references: `32b87aa`
- E5 stability-analysis implementation: `7d62a54`.
- E5 refinement results and this detailed handoff: `a5d0a07`.
