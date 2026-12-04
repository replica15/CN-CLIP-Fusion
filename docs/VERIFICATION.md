# Verification Record

Date: 2026-12-01 through 2026-12-04, Asia/Shanghai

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

All 23 tests passed after adding E0-E6 and closeout rank-analysis tests:
- Environment versions, project prefix, and CUDA visibility
- LMDB open and record checks for all splits
- Local checkpoint loading and GPU inference
- PEFT LoRA wrapper forward/backward
- Gradio Blocks construction was also checked manually
- E0 perfect-rank metric test
- E0 multiple-positive-caption MRR test
- E1 multi-positive contrastive loss test
- E2 pair-feature shape and gated-network output test
- E2 candidate reranking rank test
- E3 listwise positive-preference test
- E3 multiple-positive listwise test
- E4 positive retention and hardest-negative selection test
- E4 finite multi-positive hard-negative sampled loss and backward test
- E5 row-wise z-score normalization test
- E5 residual-prior ordering test
- E5 invalid-weight rejection test
- E6 visual-attribute category extraction test
- E6 deterministic structured-text and overlap test
- E6 zero-weight ordering test
- E6 negative-weight rejection test
- Closeout rank-change count test
- Closeout invalid-rank-shape test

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

## E1 text-side LoRA

- Training split: 29,783 images and 148,915 image-text pairs
- Image cache: 326.496 seconds, 1,348.4 MiB peak allocated
- Training: 2,327 steps, 336.735 seconds, 6.91 step/s
- Trainable LoRA parameters: 294,912 (0.2892% of the text tower)
- Training peak allocated: 2,250.8 MiB; reserved: 2,280.0 MiB
- Adapter size: 1,196,117 bytes
- Checkpoint selection: validation only; final checkpoint selected
- Test text-to-image R@1: 62.38 -> 69.54 (+7.16 pp)
- Test image-to-text R@1: 74.00 -> 86.00 (+12.00 pp)
- Test text-to-image R@10: 92.66 -> 95.44
- Test image-to-text R@10: 97.00 -> 99.10

Detailed configuration and metrics are in docs/E1_TEXT_LORA.md and
docs/results/E1_summary.json.

## E2 Top-50 BCE reranker

- Training Top-50 recall, image-to-text: 91.6832%
- Valid Top-50 recall: 98.10% text-to-image, 99.80% image-to-text
- Test Top-50 recall: 99.08% text-to-image, 99.90% image-to-text
- Reranker parameters: 2,098,689
- Training: 23,300 steps, 336.479 seconds
- Peak allocated VRAM: 88.4 MiB
- Selected checkpoint: step 15,000
- Test T2I R@1: 69.54 -> 69.28 (-0.26 pp)
- Test I2T R@1: 86.00 -> 85.90 (-0.10 pp)
- Test macro R@1/R@5/R@10: E1 89.86, E2 89.41 (-0.45 pp)

E2 is a negative result for direct BCE score replacement. Candidate recall is high,
so the loss is primarily caused by replacing the dual-tower ranking rather than
candidate omission. This motivates E3 listwise ranking and E5 residual fusion.

## E3 listwise softmax reranker

- Selected temperature: 0.10
- Training: 2,800 steps, 20 epochs, 494.427 seconds
- Trainable parameters: 2,098,689
- Peak allocated VRAM: 1,059.5 MiB
- Validation macro mean recall: 87.7933
- Test T2I R@1: 69.54 -> 72.16 (+2.62 pp)
- Test I2T R@1: 86.00 -> 87.30 (+1.30 pp)
- Test T2I R@5/R@10: 91.48/95.44 -> 91.56/95.62
- Test I2T R@5/R@10: 97.60/99.10 -> 97.80/99.10
- E3 improves over E2 by +2.88 T2I R@1 and +1.40 I2T R@1

The selected reranker is packaged at
`artifacts/rerankers/e3_listwise/final.pt`.

## E3 multi-seed replication

- Seeds: 42, 43, 44 with an identical fixed configuration
- Test T2I R@1: 72.0533 mean, 0.2759 sample std, 95% CI [71.3679, 72.7388]
- Test I2T R@1: 87.4667 mean, 0.2887 sample std, 95% CI [86.7496, 88.1838]
- Test macro mean recall: 90.5222 mean, 0.2358 sample std, 95% CI [89.9366, 91.1079]
- E1 test baselines: 69.58 T2I R@1, 86.00 I2T R@1, 89.86 macro recall
- Both R@1 delta confidence intervals exclude zero
- I2T R@5/R@10 improvements are not consistent across every seed

Seed checkpoints are `final.pt` (seed 42), `seed_43.pt` and `seed_44.pt` under
`artifacts/rerankers/e3_listwise`.

## E4 rank-biased hard negatives

- Initialization: fixed E3 seed-42 final checkpoint
- Per group: all positives, 16 current hardest negatives, 8 uniform controls
- Training: 10 epochs, 1,400 steps, batch 1,024 groups, learning rate 0.0002
- Seed selected checkpoints: 42/43/44 = step 600/1,300/200
- Training peak allocated: 1,059.5 MiB for every seed
- Evaluated checkpoint peak allocated: 152.0 MiB
- Seed-42 validation macro recall: 88.1800 versus 87.7933 for E3
- Seed-42 test T2I R@1: 72.16 -> 72.30
- Seed-42 test I2T R@1: 87.30 -> 88.20
- Three-seed test T2I R@1: 72.3400 mean; paired delta vs E3 +0.2867 with
  95% CI [-0.5226, 1.0960]
- Three-seed test I2T R@1: 88.0000 mean; paired delta vs E3 +0.5333 with
  95% CI [-0.3391, 1.4057]
- Three-seed test macro recall: 90.7778 mean; paired delta vs E3 +0.2556 with
  95% CI [-0.2910, 0.8021]
- E4 R@1 confidence intervals remain above the E1 baseline
- Every seed has positive R@1 point-estimate deltas against E3, but the paired
  intervals cross zero

The final test suite run logged 14 passing tests in 7.613 seconds. Packaged E4
checkpoints and SHA-256 values are under `artifacts/rerankers/e4_hard_negatives`.

## E5 residual fusion

- Writable project location: `D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`
- Migration asset check: passed on 2026-12-04
- Dataset files: 18; processed bytes: 3,425,260,930
- LMDB splits: train 148,915/29,783; valid 5,000/1,000; test 5,000/1,000
- Formula: per-query `z(E4) + 0.20 * z(E1)`
- Weight selection split: validation only
- Validation macro recall: 88.1456 pure E4 -> 88.3211 E5
- Test T2I R@1: 72.3400 -> 72.7733
- Test I2T R@1: 88.0000 -> 88.1667
- Test macro recall: 90.7778 -> 90.9122
- Test T2I R@1 paired delta vs E4: +0.4333, 95% CI [0.1883, 0.6784]
- Test I2T R@1 paired delta vs E4: +0.1667, 95% CI [-0.7057, 1.0391]
- Test macro paired delta vs E4: +0.1344, 95% CI [-0.0102, 0.2791]
- Peak evaluation allocation: 152.0 MiB; reservation: 166.0 MiB
- Fine validation grid: 16 weights from 0 to 0.50; selected 0.20 again
- Leave-one-seed-out folds: 42, 43 and 44 all select 0.20
- Direction-specific peaks: T2I 0.35, I2T 0.20
- Direction-specific validation gain over shared weight: +0.0078 macro recall
- No model training was performed for E5

The final migrated-checkout test run logged 23 passing tests in 8.610 seconds.
Asset and split verification passed in `scripts/check_assets.py`.

## E6 structured-attribute fusion

- Status: rejected on validation
- Attribute cache split: valid only
- Validation captions: 5,000
- Attribute coverage: 94.9%
- Fallback captions: 255
- Cache time: 12.617 s
- Cache peak allocation: 502.6 MiB; reservation: 570.0 MiB
- Pure E5 validation macro recall: 88.3211
- Beta=0.05 validation macro recall: 88.3144
- Beta=0.05 macro delta: -0.0067
- Selected beta: 0
- Test preparation: not run
- Test evaluation: not run
- Reason: E6 reduces exactly to E5 at beta=0

The full suite after E6 integration passed 21 tests in 9.419 seconds.

## Closeout validation

- Full test suite: 23 tests passed in 8.610 seconds
- Fixed-model rank analysis: seed 42, E5 residual weight 0.20
- T2I versus E1: 746 improved, 3,789 unchanged, 465 worsened
- T2I Top-1 corrections/regressions: 323 / 163
- I2T versus E1: 79 improved, 872 unchanged, 49 worsened
- I2T Top-1 corrections/regressions: 48 / 28
- Required files and semantic checks: passed
- JSON parse: 149 files passed
- Markdown links: 32 files / 66 links passed
- Machine-readable validation: `docs/results/CLOSEOUT_validation.json`

The final closeout validation must be rerun after all closeout documents are
finalized.

## GitHub publication verification

- Repository: `https://github.com/replica15/CN-CLIP-Fusion`
- Visibility: Private
- Local and remote first-push SHA: `0685513`
- Branch tracking: `main -> origin/main`
- Remote history: 30 commits
- README rendered on GitHub with project structure, result chart, commands and report links.
- Repository topics configured: multimodal-learning, image-text-retrieval,
  chinese-clip, flickr30k-cn, lora, pytorch, course-project.
- GitHub OAuth token stored only in Git Credential Manager.

## GitHub repository presentation

- Root README rewritten with project overview, directory map, responsibilities,
  environment, data, quick start, experiment results, error analysis and reports.
- Root dependency entry: `requirements.txt`.
- Contribution template: `contribution.txt`.
- Curated results: `results/experiments_summary.csv`,
  `results/metrics_comparison.png`, `results/README.md`.
- Proposal PDF: `docs/CN-CLIP-Fusion_V2_Proposal.pdf`.
- Target repository: `replica15/CN-CLIP-Fusion`, planned Private.
- Outstanding before making public: team member roles and project-level license.

## Git

- Branch: main
- Initial baseline commit: 0afc9ef Initial CN-CLIP-Fusion baseline archive
- E0 baseline commit: fbcd7af Add reproducible E0 retrieval baseline
- E0 reference correction: 2de6cdb Correct E0 reference model comparison
- E1 training and evaluation: b8c572f Implement and evaluate E1 text LoRA
- E2 BCE reranker: 64124b1 Implement and evaluate E2 BCE reranker
- E3 listwise reranker: 6e1857a Implement and evaluate E3 listwise reranker
- E3 multi-seed replication and handoff upgrade: 4a9a141
- E4 implementation and tests: c41f359
- E4 results, checkpoints and handoff: d42d7bd
- E5 implementation and tests: 859262b
- E5 results, migration and handoff: 82202e0
- E5 fine-grid and stability analysis code: 7d62a54
- E5 refinement results and detailed handoff: a5d0a07
- E6 implementation and tests: b25243e
- E6 rejection results and handoff: 29cb9d0
- Closeout rank analysis and validation code: b888342
- Closeout runbook and validation evidence: 8a40f3e
