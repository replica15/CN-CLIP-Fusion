# CN-CLIP-Fusion Closeout Runbook

## Purpose

This runbook is the detailed execution handoff for the completed project. It maps
each stage to its command, observed result and output locations.

Current authoritative project:

`D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`

## Step 0: environment and assets

### Asset check

Command:

```powershell
..venvScriptspython.exe scriptscheck_assets.py
```

Observed result on the writable checkout:

- Asset verification: passed
- Dataset files: 18
- Processed bytes: 3,425,260,930
- Train: 29,783 images / 148,915 pairs
- Valid: 1,000 images / 5,000 pairs
- Test: 1,000 images / 5,000 pairs

Evidence locations:

- stdout log: `logs/asset-check-e5.txt`
- tracked manifest: `docs/asset-manifest.json`
- environment details: `docs/ENVIRONMENT.md`

### Regression suite

Command:

```powershell
..venvScriptspython.exe scriptsun_smoke_tests.py
```

Latest result:

- 23 tests passed
- Wall time: 8.610 seconds

Coverage areas:

- Environment, CUDA, package versions
- LMDB splits and record counts
- Local CLIP weight inference
- PEFT LoRA forward/backward
- E0-E6 metric/loss/attribute tests
- Closeout rank-change tests

Evidence:

- stdout: `logs/smoke-tests.txt`

## Experimental execution map

| Stage | Command entry | Main observed result | Primary output |
|---|---|---|---|
| E0 | `scripts/run_e0.py` | Test T2I/I2T R@1 = 62.38 / 74.00 | `docs/results/E0_test_metrics.json` |
| E1 | `scripts/train_e1.py` | Test R@1 = 69.54 / 86.00; 336.735 s training | `docs/results/E1_summary.json` |
| E2 | `scripts/train_e2.py` | Test R@1 = 69.28 / 85.90; negative result | `docs/results/E2_summary.json` |
| E3 | `scripts/train_e3.py` | 3-seed R@1 = 72.0533 / 87.4667 | `docs/results/E3_multiseed_summary.json` |
| E4 | `scripts/train_e4.py` | 3-seed R@1 = 72.3400 / 88.0000 | `docs/results/E4_multiseed_summary.json` |
| E5 | `scripts/select_e5_residual.py` | Lambda 0.20; 3-seed R@1 = 72.7733 / 88.1667 | `docs/results/E5_multiseed_summary.json` |
| E6 | `scripts/select_e6_attribute.py` | Beta 0; negative result; no test evaluation | `docs/results/E6_summary.json` |

## E0 baseline

Command:

```powershell
..venvScriptspython.exe scriptsun_e0.py --split test --batch-size 32 --device cuda
```

Observed result:

- T2I R@1/R@5/R@10: 62.38/86.60/92.66
- I2T R@1/R@5/R@10: 74.00/93.30/97.00
- Wall time: 31.658 s

Files:

- core: `src/cn_clip_fusion/e0.py`
- script: `scripts/run_e0.py`
- result: `docs/results/E0_test_metrics.json`
- report: `docs/E0_BASELINE.md`

## E1 text LoRA

Commands:

```powershell
..venvScriptspython.exe scriptsprepare_e1.py --splits train,valid --batch-size 64
..venvScriptspython.exe scripts	rain_e1.py --batch-size 64 --max-epochs 1 --seed 42
..venvScriptspython.exe scriptsevaluate_e1.py --checkpoint artifactsadapterse1_text_lorainal.pt --splits valid,test
```

Observed result:

- Training: 2,327 steps, 336.735 s
- Trainable parameters: 294,912
- Peak training allocation: 2,250.8 MiB
- Test R@1: T2I 69.54; I2T 86.00

Files:

- core: `src/cn_clip_fusion/e1.py`
- adapter: `artifacts/adapters/e1_text_lora/final.pt`
- summary: `docs/results/E1_summary.json`
- report: `docs/E1_TEXT_LORA.md`

## E2 BCE negative result

Observed result:

- 23,300 steps; 336.479 s
- Direct score replacement did not improve test macro recall
- Test R@1: T2I 69.28; I2T 85.90

Files:

- core: `src/cn_clip_fusion/e2.py`
- checkpoint: `artifacts/rerankers/e2_bce/final.pt`
- summary: `docs/results/E2_summary.json`
- report: `docs/E2_BCE_RERANKER.md`

E2 is retained as a necessary negative control for E3/E4.

## E3 listwise reranker

Observed result:

- Seed-42 training: 2,800 steps, 494.427 s
- Test R@1: T2I 72.16; I2T 87.30
- Three-seed mean: 72.0533 / 87.4667

Files:

- core: `src/cn_clip_fusion/e3.py`
- checkpoints: `artifacts/rerankers/e3_listwise/`
- multiseed summary: `docs/results/E3_multiseed_summary.json`
- reports: `docs/E3_LISTWISE.md`, `docs/E3_REPLICATION.md`

## E4 rank-biased hard negatives

Observed result:

- Seed training times: 360.311/341.347/339.008 s
- Three-seed test R@1: T2I 72.3400; I2T 88.0000
- Peak training allocation: 1,059.5 MiB

Files:

- core: `src/cn_clip_fusion/e4.py`
- checkpoints: `artifacts/rerankers/e4_hard_negatives/`
- multiseed summary: `docs/results/E4_multiseed_summary.json`
- reports: `docs/E4_HARD_NEGATIVES.md`, `docs/E4_REPLICATION.md`

## E5 primary method

Commands:

```powershell
..venvScriptspython.exe scriptsselect_e5_residual.py
..venvScriptspython.exe scriptsevaluate_e5.py --seed 42 --weight 0.20 --splits valid,test --output-dir docsesults --prefix E5
..venvScriptspython.exe scriptssummarize_e5_seeds.py
..venvScriptspython.exe scriptsanalyze_e5_stability.py
..venvScriptspython.exe scriptsanalyze_e5_errors.py
```

Observed result:

- Formula: `z(E4) + 0.20 * z(E1)`
- Validation selected lambda 0.20
- Fine-grid and leave-one-seed-out checks also selected 0.20
- Three-seed test R@1: T2I 72.7733; I2T 88.1667
- Three-seed macro recall: 90.9122

Rank-change result versus E1:

- T2I: 746 improved, 465 worsened, 323 Top-1 corrections, 163 regressions
- I2T: 79 improved, 49 worsened, 48 Top-1 corrections, 28 regressions

Files:

- core: `src/cn_clip_fusion/e5.py`
- config: `artifacts/fusion/e5_residual/config.json`
- selection: `docs/results/E5_selection.json`
- fine-grid: `docs/results/E5_refinement_selection.json`
- stability: `docs/results/E5_refinement_analysis.json`
- error analysis: `docs/results/E5_error_analysis.json`
- multiseed summary: `docs/results/E5_multiseed_summary.json`
- reports: `docs/E5_RESIDUAL_FUSION.md`, `docs/E5_REPLICATION.md`
- detailed handoff: `docs/E5_HANDOFF.md`

## E6 rejected experiment

Commands for reproduction of the rejection:

```powershell
..venvScriptspython.exe scriptsprepare_e6.py --splits valid
..venvScriptspython.exe scriptsselect_e6_attribute.py
..venvScriptspython.exe scriptssummarize_e6.py
```

Observed result:

- Validation attribute coverage: 94.9%
- Pure E5 validation macro: 88.3211
- Best nonzero beta=0.05 validation macro: 88.3144
- Delta: -0.0067
- Selected beta: 0
- Test: not prepared, not evaluated

Files:

- core: `src/cn_clip_fusion/e6.py`
- selection: `docs/results/E6_selection.json`
- summary: `docs/results/E6_summary.json`
- rejected config: `artifacts/fusion/e6_attributes/config.json`
- reports: `docs/E6_ATTRIBUTE_FUSION.md`, `docs/E6_HANDOFF.md`

## Final consistency validation

Command:

```powershell
..venvScriptspython.exe scriptsinalize_closeout.py
```

Observed result:

- Required files: passed
- JSON parse: 149 files passed
- Markdown links: 32 files, 66 links, zero missing
- Semantic checks: passed
- Overall: passed

Output:

- closeout validation: `docs/results/CLOSEOUT_validation.json`

## File map

### Code

- `src/cn_clip_fusion/`: E0-E6 and closeout implementation
- `scripts/`: preparation, training, selection, evaluation and reporting CLIs
- `tests/`: 23 regression tests

### Models and configurations

- `artifacts/adapters/e1_text_lora/final.pt`
- `artifacts/rerankers/e2_bce/final.pt`
- `artifacts/rerankers/e3_listwise/`
- `artifacts/rerankers/e4_hard_negatives/`
- `artifacts/fusion/e5_residual/config.json`
- `artifacts/fusion/e6_attributes/config.json`

### Reports

- baseline and experiment reports: `docs/E0_*.md` through `docs/E6_*.md`
- E5 detailed implementation: `docs/E5_HANDOFF.md`
- E6 detailed implementation: `docs/E6_HANDOFF.md`
- experiment index: `docs/EXPERIMENT_INDEX.md`
- verification evidence: `docs/VERIFICATION.md`
- known limitations: `docs/KNOWN_ISSUES.md`
- current state: `PROJECT_STATUS.md`

### Curated repository outputs

- root project guide: `README.md`
- core dependencies: `requirements.txt`
- team contribution template: `contribution.txt`
- proposal PDF: `docs/CN-CLIP-Fusion_V2_Proposal.pdf`
- human-readable summary table: `results/experiments_summary.csv`
- R@1 comparison chart: `results/metrics_comparison.png`
- results guide: `results/README.md`

### Results

- metrics and selections: `docs/results/`
- per-seed results: `docs/results/seeds/`
- checkpoint-selection curves: `docs/results/checkpoints/`
- closeout validation: `docs/results/CLOSEOUT_validation.json`

### Logs and large caches

- runtime logs: `logs/` (ignored by Git)
- feature/candidate caches: `experiments/E0-E6/` (ignored by Git)
- source dataset and model weights: `datasets/`, `pretrained_weights/`

## Final decision

- Primary method: E5 residual fusion with lambda=0.20.
- E6: rejected on validation; no test result.
- Main remaining work: final report, presentation/demo and independent qualitative
  examples. No further test-driven tuning is planned.

## Closeout Git

- Rank analysis and validation implementation: `b888342`.
- Closeout runbook, rank report and validation evidence: `8a40f3e`.
