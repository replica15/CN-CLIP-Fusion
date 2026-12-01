# E0 Zero-Shot Dual-Tower Retrieval Baseline

## Position

This experiment runs only from the authoritative delivery copy:

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

The former course-directory path is retained for recovery only and is not an active
execution path.

## Purpose

E0 establishes the untrained Chinese-CLIP ViT-B/16 baseline before any LoRA or
reranking changes. It measures text-to-image and image-to-text retrieval on the
held-out Flickr30K-CN test split.

## Protocol

- Model: Chinese-CLIP ViT-B-16 with the verified local checkpoint.
- Split: test only, 1,000 images and 5,000 Chinese captions.
- Image representation: normalized global image feature.
- Text representation: normalized global BERT feature.
- Similarity: cosine similarity through the model's frozen `logit_scale`.
- Text-to-image annotations: each caption maps to its source image.
- Image-to-text annotations: each image maps to all five associated captions.
- Metrics: R@1, R@5, R@10 and MRR.
- Multiple positive captions use the best positive rank for image-to-text.

## Results

| Direction | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Text-to-image | 62.38 | 86.60 | 92.66 | 73.13 |
| Image-to-text | 74.00 | 93.30 | 97.00 | 82.16 |

Additional values:

- Image-to-text MRR: 82.1620
- Text-to-image median rank: 1, mean rank: 5.1388
- Image-to-text median rank: 1, mean rank: 2.6760

## Runtime

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Model load: 1.844 s
- Text feature inference: 14.565 s
- Image feature inference: 13.950 s
- Metric computation: 0.252 s
- Total wall time: 31.658 s
- Peak allocated VRAM: 1,034.1 MiB
- Peak reserved VRAM: 1,320.0 MiB

## Reproducible command

    .\.venv\Scripts\python.exe scripts\run_e0.py --split test --batch-size 32 --device cuda --force

Cached reruns omit `--force` and complete metric evaluation in under one second.

## Artifacts

- Metrics: `docs/results/E0_test_metrics.json`
- Feature cache: `experiments/E0/test_features.npz`
- Top-50 cache: `experiments/E0/test_top50.npz`
- Official text-to-image cross-check: `docs/results/E0_official_t2i.json`
- Official image-to-text cross-check: `docs/results/E0_official_i2t.json`

The large feature and candidate files are intentionally excluded from Git.

## Cross-check and reference comparison

The project metric implementation and the original Chinese-CLIP scripts produce
identical values:

- Text-to-image: 62.38 / 86.60 / 92.66
- Image-to-text: 74.00 / 93.30 / 97.00

The earlier concern incorrectly compared these results with the ViT-H/14 row.
The correct Chinese-CLIP ViT-B/16 reference in the vendored `Results.md` is:

| Direction | Metric | Local | Official ViT-B/16 | Difference |
|---|---|---:|---:|---:|
| Text-to-image | R@1 | 62.38 | 62.7 | -0.32 pp |
| Text-to-image | R@5 | 86.60 | 86.9 | -0.30 pp |
| Text-to-image | R@10 | 92.66 | 92.8 | -0.14 pp |
| Image-to-text | R@1 | 74.00 | 74.6 | -0.60 pp |
| Image-to-text | R@5 | 93.30 | 93.5 | -0.20 pp |
| Image-to-text | R@10 | 97.00 | 97.1 | -0.10 pp |

The maximum R@K difference is 0.60 percentage points. The local result is a close
reproduction of the correct ViT-B/16 reference. The 71.2/81.6 pair belongs to
ViT-H/14 and is not an appropriate comparator for the current checkpoint.

The small remaining gap is consistent with hardware kernels, decoder/resampling
differences and the published run's environment. No data or checkpoint replacement
is justified by this evidence.

## Decision for downstream experiments

Use the measured local E0 values as the comparison baseline for E1-E7. The correct
ViT-B/16 reference is 62.7/86.9/92.8 and 74.6/93.5/97.1; do not use the ViT-H/14
row for comparisons.
