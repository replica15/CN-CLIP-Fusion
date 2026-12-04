# E2 Top-50 BCE Reranker

## Position

All experiments run from:

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

## Scope

E2 adds a lightweight pointwise BCE reranker on top of the E1 dual encoder. It
answers whether local image-text pair interaction helps after text-side LoRA.

Hard-negative rank-biased sampling was deliberately reserved for E4, now
documented in `docs/E4_HARD_NEGATIVES.md`. E2 samples uniform negative texts
from the Top-50 candidates while excluding every caption belonging to the query
image.

## Features

For image feature `v` and text feature `t`:

    z = [v; t; v * t; abs(v - t)]

The pair feature has 2,048 dimensions. The reranker is a gated two-layer MLP shared
by text-to-image and image-to-text retrieval. Swapped pair features are also used
during training so the scorer is not tied to one retrieval direction.

## Candidate protocol

- Candidate depth: Top-50.
- Retrieval base: E1 text LoRA plus frozen image features.
- Text-to-image: each caption queries candidate images.
- Image-to-text: each image queries candidate captions.
- All captions associated with the query image are removed from training negatives.
- Training chooses one present positive and ten uniform Top-50 negatives per image.
- Validation selects the reranker checkpoint. Test is evaluated after selection.
- Report Top-50 Recall as the reranking upper bound.

## Planned commands

    .\.venv\Scripts\python.exe scripts\prepare_e2.py --text-splits train,valid --candidate-splits train,valid
    .\.venv\Scripts\python.exe scripts\train_e2.py --batch-images 128 --max-epochs 3
    .\.venv\Scripts\python.exe scripts\select_e2_checkpoint.py
    .\.venv\Scripts\python.exe scripts\evaluate_e2.py --checkpoint artifacts\rerankers\e2_bce\final.pt --splits test

## Status

- [x] Cache E1-adapted train/valid/test text features.
- [x] Construct train/valid/test Top-50 candidates and measure candidate recall.
- [x] Train the shared gated BCE reranker.
- [x] Select a checkpoint on valid.
- [x] Evaluate the selected reranker on test.

## Candidate coverage

| Split | Text-to-image Top-50 Recall | Image-to-text Top-50 Recall |
|---|---:|---:|
| Train | n/a | 91.6832 |
| Valid | 98.10 | 99.80 |
| Test | 99.08 | 99.90 |

Training uses only image-to-text candidates, with swapped pair features to cover
both directions.

## Training result

- Selected checkpoint: step 15,000
- Training steps: 23,300 (100 epochs)
- Training time: 336.479 seconds
- Peak allocated VRAM: 88.4 MiB
- Peak reserved VRAM: 128.0 MiB
- Reranker parameters: 2,098,689
- Artifact: `artifacts/rerankers/e2_bce/final.pt`
- Artifact SHA-256:
  `ad843ea21a9c812c57c1b326d0d50217f679220464df40e1e7a30cc0c0e4331c`

## Validation result

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 valid | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| E2 valid | 63.02 | 86.22 | 91.68 | 83.80 | 96.60 | 98.40 |
| Delta | +0.28 | -0.50 | -0.62 | +1.50 | +0.60 | +0.30 |

## Test result

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 test | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| E2 test | 69.28 | 90.30 | 94.46 | 85.90 | 97.70 | 98.80 |
| Delta | -0.26 | -1.18 | -0.98 | -0.10 | +0.10 | -0.30 |

## Conclusion

BCE pair interaction produces a small validation gain in R@1 but does not improve
the macro recall on test. Directly replacing the dual-tower ranking with the BCE
score is therefore unstable. This is a useful negative result: Top-50 recall is
high, so the main problem is score replacement rather than candidate loss. E3
will test listwise ranking and E5 will retain the dual-tower prior through residual
score fusion.

## Artifacts

- Structured summary: `docs/results/E2_summary.json`
- Validation selection: `docs/results/E2_selection.json`
- E2 validation metrics: `docs/results/E2_valid_metrics.json`
- E2 test metrics: `docs/results/E2_test_metrics.json`
- Checkpoint selection details: `docs/results/checkpoints/E2_valid_*.json`
