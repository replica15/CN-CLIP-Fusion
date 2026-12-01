# Verification Record

Date: 2026-12-01, Asia/Shanghai

## Asset verification

- Flickr30K-CN files: 18
- Processed dataset bytes: 3,425,260,930
- Dataset zip SHA-256: passed
- Chinese-CLIP archive SHA-256: passed
- ViT-B/16 weight SHA-256: passed
- Source/destination copy sizes:
  - Dataset: 21 files including download and README, 5,931,672,064 bytes
  - Official code: 80 files, 3,667,744 bytes
  - Initial venv copy: 36,133 files, 4,827,739,233 bytes

## LMDB records

- train: 29,783 images, 148,915 pairs
- valid: 1,000 images, 5,000 pairs
- test: 1,000 images, 5,000 pairs

## Environment

- Python 3.9.25
- PyTorch 1.12.1+cu113
- torchvision 0.13.1+cu113
- Transformers 4.30.2
- timm 1.0.27
- lmdb 1.3.0
- peft 0.4.0
- jieba 0.42.1
- gradio 4.44.1
- CUDA available: yes
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- sys.prefix points to the project .venv

## Model smoke test

- Loaded local ViT-B/16 checkpoint
- Ran GPU inference with the vendored Chinese-CLIP code
- 杰尼龟: 0.001251
- 妙蛙种子: 0.054901
- 小火龙: 0.000691
- 皮卡丘: 0.943359
- Peak allocated VRAM: 380.7 MiB

## Test suite

All 7 tests passed after adding E0 metric tests:
- Environment versions, project prefix, and CUDA visibility
- LMDB open and record checks for all splits
- Local checkpoint loading and GPU inference
- PEFT LoRA wrapper forward/backward
- Gradio Blocks construction was also checked manually
- E0 perfect-rank metric test
- E0 multiple-positive-caption MRR test

The full unittest output is in logs/smoke-tests.txt and ignored by Git.

## E0 retrieval baseline

- Split: Flickr30K-CN test
- Images: 1,000
- Captions: 5,000
- Text-to-image: R@1 62.38, R@5 86.60, R@10 92.66, MRR 73.13
- Image-to-text: R@1 74.00, R@5 93.30, R@10 97.00, MRR 82.16
- Total wall time: 31.658 seconds
- Peak allocated VRAM: 1,034.1 MiB
- Original Chinese-CLIP scripts confirmed the same metrics
- Correct ViT-B/16 reference R@1: 62.7 text-to-image, 74.6 image-to-text
- Local minus reference: -0.32 and -0.60 percentage points

Detailed methodology and discrepancy analysis are in docs/E0_BASELINE.md.

## Git

- Branch: main
- Initial baseline commit: 0afc9ef Initial CN-CLIP-Fusion baseline archive
