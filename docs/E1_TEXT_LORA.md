# E1 Text-Side LoRA Adaptation

## Position

All E1 commands run from the authoritative project copy:

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

## Motivation

The RTX 4060 Laptop has 8 GB VRAM. E1 avoids keeping both the image tower and text
tower in the training graph:

1. Freeze the image tower and extract all training image features once.
2. Remove the image tower from GPU memory during text training.
3. Add LoRA only to BERT query/value projections.
4. Train symmetric contrastive retrieval against cached image features.

Duplicate images inside a batch are treated as multiple positives, preventing
false-negative penalties for different captions of the same image.

## Initial configuration

- Base checkpoint: Chinese-CLIP ViT-B/16
- Trainable modules: text BERT `query` and `value`
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Candidate batch size: 64
- Gradient accumulation: 1
- Candidate learning rate: 1e-4
- Warmup: 100 optimizer steps
- Max image side VRAM target: below 3 GiB
- Training pairs: 148,915
- Validation images/captions: 1,000 / 5,000
- Test images/captions: 1,000 / 5,000

## Commands

Prepare frozen image-feature caches:

    .\.venv\Scripts\python.exe scripts\prepare_e1.py --splits train,valid --batch-size 64

Train:

    .\.venv\Scripts\python.exe scripts\train_e1.py --batch-size 64 --max-epochs 1

Evaluate:

    .\.venv\Scripts\python.exe scripts\evaluate_e1.py --checkpoint experiments\E1\text_lora\checkpoints\final.pt --splits valid,test

## Status

- [x] E1 module, CLIs, and multi-positive loss test implemented.
- [x] Frozen train/valid image feature caches created.
- [x] 8 GB GPU memory pilot completed.
- [x] Full E1 training completed.
- [x] Validation and test metrics recorded.

## Resource result

| Item | Value |
|---|---:|
| Training images | 29,783 |
| Training pairs | 148,915 |
| Train image cache time | 326.496 s |
| Train image cache peak allocated | 1,348.4 MiB |
| Training steps | 2,327 |
| Training time | 336.735 s |
| Training speed | 6.91 step/s |
| Trainable LoRA parameters | 294,912 |
| Trainable fraction of text tower | 0.2892% |
| Training peak allocated | 2,250.8 MiB |
| Training peak reserved | 2,280.0 MiB |
| Evaluation peak allocated | 502.6 MiB |
| Adapter checkpoint size | 1,196,117 bytes |

The 8 GB memory constraint is satisfied with more than 5.5 GiB of VRAM left
outside the measured peak allocation.

## Validation results

Checkpoint selection used validation data only. The selection metric was the
average of text-to-image and image-to-text R@1/R@5/R@10.

| Checkpoint | Macro mean recall |
|---|---:|
| final (2,327 steps) | 86.3600 |
| step 1,500 | 86.2933 |
| step 2,000 | 86.2933 |
| step 1,000 | 85.7667 |
| step 500 | 85.3933 |

The final checkpoint was selected.

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E0 valid | 54.46 | 80.80 | 87.68 | 68.80 | 90.60 | 94.60 |
| E1 valid | 62.74 | 86.72 | 92.30 | 82.30 | 96.00 | 98.10 |
| Delta | +8.28 | +5.92 | +4.62 | +13.50 | +5.40 | +3.50 |

## Test results

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| E0 test | 62.38 | 86.60 | 92.66 | 74.00 | 93.30 | 97.00 |
| E1 test | 69.54 | 91.48 | 95.44 | 86.00 | 97.60 | 99.10 |
| Delta | +7.16 | +4.88 | +2.78 | +12.00 | +4.30 | +2.10 |

E1 improves both retrieval directions on both splits. The strongest gain is
image-to-text R@1, which rises by 12.00 percentage points on the test split.

## Artifacts

- Summary: `docs/results/E1_summary.json`
- Validation selection: `docs/results/E1_selection.json`
- E0 validation baseline: `docs/results/E0_valid_metrics.json`
- E1 validation metrics: `docs/results/E1_valid_metrics.json`
- E1 test metrics: `docs/results/E1_test_metrics.json`
- Packaged adapter: `artifacts/adapters/e1_text_lora/final.pt`
- Training output adapter: `experiments/E1/text_lora/checkpoints/final.pt`
- Training log: `experiments/E1/text_lora/train.jsonl`
- Train image cache: `experiments/E1/train_image_features.npz`
