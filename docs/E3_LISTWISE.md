# E3 Listwise Softmax Reranker

## Position

All commands run from:

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

## Change from E2

E3 keeps the E1 dual encoder, Top-50 candidates, 2,048-dimensional pair features
and gated MLP. The only intended method change is the training objective:

- E2: pointwise BCE on one positive and ten sampled negatives.
- E3: listwise softmax over a complete candidate list.
- E4: hard-negative ranking-biased sampling, now completed in
  `docs/E4_HARD_NEGATIVES.md`.

For list `L` with positive positions `P` and reranker logits `s`, the training loss
is:

    -log(sum_{j in P} exp(s_j / tau) / sum_{k in L} exp(s_k / tau))

Multiple captions belonging to the same image are all treated as positive.

## Candidate directions

E2 trained on image-to-text lists and used swapped pair features for the reverse
direction. E3 builds and trains explicit lists in both directions:

- image query -> 50 candidate captions
- text query -> 50 candidate images

This removes the E2 approximation before evaluating the listwise objective.

Prepare the explicit bidirectional caches:

    .\.venv\Scripts\python.exe scripts\prepare_e3.py --splits train,valid

## Temperature selection

The planned temperature values are `tau=0.07` and `tau=0.10`. Both models are
selected only on validation data; test is evaluated once with the chosen model.

Train either temperature:

    .\.venv\Scripts\python.exe scripts\train_e3.py --output-dir experiments\E3\tau_010 --temperature 0.10 --batch-groups 1024 --max-epochs 3 --seed 42

Compare checkpoints and temperatures:

    .\.venv\Scripts\python.exe scripts\select_e3_checkpoint.py --run-dirs experiments\E3\tau_007 experiments\E3\tau_010

Evaluate a selected checkpoint:

    .\.venv\Scripts\python.exe scripts\evaluate_e3.py --checkpoint experiments\E3\tau_010_long\checkpoints\final.pt --splits test

## Status

- [x] Build training text-to-image candidate cache.
- [x] Implement explicit bidirectional listwise training.
- [x] Train tau=0.07 and tau=0.10.
- [x] Train the selected tau=0.10 configuration for 20 epochs.
- [x] Select on validation.
- [x] Evaluate the selected model on test.

## Candidate coverage

| Split | Text-to-image Top-50 | Image-to-text Top-50 |
|---|---:|---:|
| Train | 77.4307 | 91.6832 |
| Valid | 98.10 | 99.80 |
| Test | 99.08 | 99.90 |

Training only uses groups with at least one positive in the candidate list:
115,306 text-to-image groups and 27,306 image-to-text groups.

## Temperature selection

The 3-epoch runs gave:

| Temperature | Valid macro mean recall |
|---|---:|
| 0.10 | 85.6233 |
| 0.07 | 85.5933 |

The 0.10 temperature was selected for a longer convergence run. Its final
checkpoint reached valid macro mean recall 87.7933 and was selected.

## Training resources

- Steps: 2,800
- Epochs: 20
- Batch size: 1,024 candidate groups
- Training time: 494.427 seconds
- Trainable parameters: 2,098,689
- Peak allocated VRAM: 1,059.5 MiB
- Peak reserved VRAM: 1,148.0 MiB

## Validation results

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| E2 | 63.02 | 86.22 | 91.68 | 83.80 | 96.60 | 98.40 |
| E3 | 65.50 | 87.52 | 93.24 | 84.90 | 97.00 | 98.60 |

## Test results

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| E2 | 69.28 | 90.30 | 94.46 | 85.90 | 97.70 | 98.80 |
| E3 | 72.16 | 91.56 | 95.62 | 87.30 | 97.80 | 99.10 |

E3 improves over E1 by +2.62 T2I R@1 and +1.30 I2T R@1. It also improves over
E2 by +2.88 and +1.40 respectively.

## Multi-seed check

Seeds 42, 43 and 44 used the same fixed configuration. Mean test R@1 is
72.0533 for text-to-image and 87.4667 for image-to-text. The corresponding
95% t intervals are [71.3679, 72.7388] and [86.7496, 88.1838], and both
intervals lie above the E1 baseline. The macro mean recall is 90.5222 versus
89.86 for E1. Full seed and confidence-interval statistics are in
`docs/results/E3_multiseed_summary.json`.

## Artifacts

- Structured summary: `docs/results/E3_summary.json`
- Validation selection: `docs/results/E3_selection.json`
- Validation metrics: `docs/results/E3_valid_metrics.json`
- Test metrics: `docs/results/E3_test_metrics.json`
- Packaged reranker: `artifacts/rerankers/e3_listwise/final.pt`
- Seed 43 checkpoint: `artifacts/rerankers/e3_listwise/seed_43.pt`
- Seed 44 checkpoint: `artifacts/rerankers/e3_listwise/seed_44.pt`
