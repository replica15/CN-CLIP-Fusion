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

## Cross-check and discrepancy

The project metric implementation and the original Chinese-CLIP scripts produce
identical values:

- Text-to-image: 62.38 / 86.60 / 92.66
- Image-to-text: 74.00 / 93.30 / 97.00

The published Chinese-CLIP ViT-B/16 zero-shot table reports R@1 of 71.2 for
text-to-image and 81.6 for image-to-text. The current local result is therefore a
valid, reproducible local baseline but is not yet a numerical reproduction of the
public table. Candidate causes are the ModelScope checkpoint mirror, translation
version of the Flickr30K-CN test set, or the upstream evaluation release. This
must be resolved before making a paper-reproduction claim.

## Decision for downstream experiments

Use the measured local E0 values as the comparison baseline for E1-E7. Do not
substitute the published table for local E0.
