# CN-CLIP-Fusion Work Timeline

Timezone: Asia/Shanghai

The 2026-12-01 entries are derived from Git author timestamps and result-file
modification times. E4 entries use 2026-12-04 execution timestamps. Earlier work
is recorded at date-level precision where exact timestamps are not available.

## 1. Project selection and proposal

| Date | Work | Output / decision |
|---|---|---|
| 2026-11-30 | Compared multimodal course projects suitable for a single RTX 4060 Laptop. | Selected Chinese-CLIP ViT-B/16 as a reproducible bilingual retrieval baseline. |
| 2026-11-30 | Reviewed model scale, dataset requirements and 8 GB VRAM constraints. | Chose a text-side LoRA plus Top-50 reranking plan instead of full dual-tower fine-tuning. |
| 2026-11-30 | Prepared and reviewed the final course proposal. | Final V2 proposal; later archived outside the current project output. |

## 2. Data and project preparation

| Date | Work | Output / decision |
|---|---|---|
| 2026-11-30 to 2026-12-01 | Downloaded Flickr30K-CN from the official `OFA-Sys/chinese-clip-eval` source. | Raw archive, 2,506,410,265 bytes; SHA-256 verified. |
| 2026-12-01, morning | Verified all 18 extracted TSV/JSONL/LMDB files and record counts. | Train: 29,783 images / 148,915 pairs; valid and test: 1,000 images / 5,000 pairs each. |
| 2026-12-01, morning | Audited local Python, CUDA, disk and dependency assets. | Found a usable PyTorch 1.12.1+cu113 environment on the RTX 4060. |
| 2026-12-01, morning | First project location was blocked by a Windows ACL owned by `CodexSandboxOnline`. | Created a clean writable delivery mirror and documented the location change. |
| 2026-12-01, afternoon | Copied the GPU virtual environment and verified CUDA from the copied environment. | Project-local `.venv`; system prefix points inside the project. |
| 2026-12-01, afternoon | Downloaded and verified Chinese-CLIP source and ViT-B/16 weights. | Source archive SHA-256 `bbb9a2...9c8`; weight SHA-256 `5997ef...ecde`. |
| 2026-12-01, afternoon | Installed LMDB, PEFT, jieba, Gradio and compatible dependencies. | Environment imports, CUDA inference and LoRA smoke checks passed. |

## 3. Baseline archive handoff

| Time | Work | Evidence |
|---|---|---|
| 20:02 | Created the delivery project structure, README, source package, scripts and tests. | `README.md`, `PROJECT_STATUS.md`, `src/`, `scripts/`, `tests/`. |
| 20:04 | Copied `D:/ai_work/vqa-model/venv` to project `.venv`. | 36,133 files initially; CUDA verified after copy. |
| 20:12-20:14 | Added data/asset checks, smoke tests and dependency lock. | Asset, LMDB, model, PEFT and Gradio checks. |
| 20:15:54 | Created initial Git commit. | `0afc9ef Initial CN-CLIP-Fusion baseline archive`. |
| 20:16:08 | Recorded baseline handoff. | `9fa3b95 Record verified baseline handoff`. |
| 20:16 | Final bootstrap check passed. | 5 tests passed; sample GPU inference and all local assets verified. |

## 4. E0 zero-shot dual-tower baseline

| Time | Work | Evidence / decision |
|---|---|---|
| 20:20-20:23 | Implemented E0 extraction and evaluation; documented official metric definitions. | `scripts/run_e0.py`, `src/cn_clip_fusion/e0.py`. |
| 20:23 | Ran E0 test extraction with FP32 on 1,000 images and 5,000 captions. | 31.658 s wall time; 1,034.1 MiB peak allocated. |
| 20:25 | Produced test metrics and independently reproduced them with original Chinese-CLIP scripts. | T2I 62.38/86.60/92.66; I2T 74.00/93.30/97.00. |
| 20:27:06 | Committed E0 implementation and results. | `fbcd7af Add reproducible E0 retrieval baseline`. |
| 20:27:14 | Recorded E0 handoff. | `c2e984a Record E0 handoff commit`. |
| 20:35 | Corrected the comparison baseline after diagnosing a large apparent gap. | `71.2/81.6` belongs to ViT-H/14; correct ViT-B/16 reference is `62.7/74.6`. |
| 20:35:22 | Committed corrected reference analysis. | `2de6cdb Correct E0 reference model comparison`. |

E0 conclusion: local ViT-B/16 result is a close reproduction, with only -0.32 T2I
R@1 and -0.60 I2T R@1 percentage points versus the correct official row.

## 5. E1 text-side LoRA

| Time | Work | Evidence / decision |
|---|---|---|
| 20:39-20:47 | Implemented decoupled text LoRA and cached train/valid image features. | Train image feature extraction: 326.496 s, 1,348.4 MiB peak. |
| 20:48 | Ran a 100-step GPU pilot and fixed a mixed-precision type mismatch. | Pilot completed; peak 2,250.8 MiB. |
| 20:49-20:55 | Trained one full epoch over 148,915 pairs. | 2,327 steps, 336.735 s, 6.91 step/s, 294,912 trainable parameters. |
| 20:56 | Compared step-500/1000/1500/2000/final checkpoints using valid only. | Final checkpoint selected by bidirectional macro recall. |
| 20:57 | Evaluated selected checkpoint on valid and test. | Test T2I R@1 69.54; I2T R@1 86.00. |
| 21:00:17 | Wrote E1 summary. | `docs/results/E1_summary.json`. |
| 21:00:27 | Committed E1 implementation. | `b8c572f Implement and evaluate E1 text LoRA`. |
| 21:00:37 | Recorded E1 handoff. | `af3f621 Record E1 handoff commit`. |

E1 conclusion: text LoRA improved test T2I R@1 by +7.16 and I2T R@1 by +12.00
percentage points while staying below the 8 GB VRAM limit.

## 6. E2 Top-50 BCE reranker

| Time | Work | Evidence / decision |
|---|---|---|
| 21:06-21:20 | Implemented E1 text-feature caching, Top-50 candidates and gated BCE reranker. | `scripts/prepare_e2.py`, `train_e2.py`, `evaluate_e2.py`, `src/cn_clip_fusion/e2.py`. |
| 21:20-21:21 | Built valid and train candidates. | Valid Top-50 recall: 98.10 T2I / 99.80 I2T; train I2T recall: 91.68. |
| 21:22 | Ran a 10-step E2 pilot. | Pipeline and checkpoint loading passed. |
| 21:23-21:27 | Trained short and longer BCE runs; the training loss initially under-converged. | Final long run: 23,300 steps, 100 epochs. |
| 21:35 | Selected step 15,000 using valid only. | Valid macro recall 86.62 versus E1 86.36. |
| 21:37 | Evaluated selected checkpoint on valid and test. | Test T2I R@1 69.28; I2T R@1 85.90. |
| 21:37:57 | Committed E2 implementation and results. | `64124b1 Implement and evaluate E2 BCE reranker`. |
| 21:38:08 | Recorded E2 handoff. | `67c0229 Record E2 handoff commit`. |

E2 conclusion: pointwise BCE direct score replacement was a negative result.
Top-50 recall was high, so candidate omission was not the main bottleneck; the
right next step was listwise optimization and, later, residual fusion.

## 7. E3 listwise softmax

| Time | Work | Evidence / decision |
|---|---|---|
| 21:44-22:00 | Added explicit bidirectional training candidate caches and listwise loss. | Train group counts: 115,306 T2I, 27,306 I2T. |
| 22:00 | Compared batch sizes 128/512/1024. | Selected 1,024 groups: 1,059.5 MiB peak, acceptable speed. |
| 22:00-22:02 | Trained `tau=0.07` and `tau=0.10` for 3 epochs. | Short-run valid macro recall: 85.59 and 85.62. |
| 22:05-22:13 | Extended selected `tau=0.10` to 20 epochs. | 2,800 steps, 494.427 s; valid macro recall 87.7933. |
| 22:13 | Evaluated selected seed-42 checkpoint on test. | T2I R@1 72.16; I2T R@1 87.30. |
| 22:14:38 | Committed E3 implementation and primary result. | `6e1857a Implement and evaluate E3 listwise reranker`. |
| 22:14:48 | Recorded E3 handoff. | `7ec7d50 Record E3 handoff commit`. |

## 8. E3 multi-seed replication

| Time | Work | Evidence / decision |
|---|---|---|
| 22:20-22:34 | Retrained fixed E3 configuration with seed 43. | 2,800 steps, 438.122 s. |
| 22:34-22:41 | Retrained fixed E3 configuration with seed 44. | 2,800 steps, 424.928 s. |
| 22:47 | Evaluated seeds 42/43/44 on the same valid/test data. | Seed test T2I R@1: 72.16/72.26/71.74. |
| 22:48:33 | Generated multi-seed aggregate statistics. | `docs/results/E3_multiseed_summary.json`. |

Multi-seed conclusion:

- Test T2I R@1: 72.0533 ± 0.2759, 95% CI [71.3679, 72.7388].
- Test I2T R@1: 87.4667 ± 0.2887, 95% CI [86.7496, 88.1838].
- Both R@1 confidence intervals exclude the E1 baseline.
- I2T R@5/R@10 improvements are not stable across every seed and should not be
  overclaimed.

## 9. E4 rank-biased hard negatives

| Time | Work | Evidence / decision |
|---|---|---|
| 2026-12-04 10:15 | Re-confirmed the clean E3 handoff and reused the existing E1/E2 caches. | `git status`, `PROJECT_STATUS.md`, `EXPERIMENT_INDEX.md`. |
| 2026-12-04 10:18-10:21 | Implemented E4 selection and unit tests. | Keep all positives, 16 hardest current negatives and 8 uniform controls; `src/cn_clip_fusion/e4.py`. |
| 2026-12-04 10:21 | Ran a 20-step GPU pilot. | Loss about 2.03; 25.42 selected candidates per group; 1,059.5 MiB peak. |
| 2026-12-04 10:22-10:28 | Trained E4 seed 42 for 1,400 steps. | 360.311 s; selected step 600 on valid. |
| 2026-12-04 10:28 | Evaluated the fixed seed-42 checkpoint on valid and test. | T2I/I2T R@1 = 72.30 / 88.20. |
| 2026-12-04 10:29-10:34 | Trained and selected seeds 43 and 44 with the same configuration. | Selected steps 1,300 and 200; peak VRAM unchanged. |
| 2026-12-04 10:34-10:36 | Evaluated both fixed seed checkpoints on valid and test. | All six seed-direction R@1 point estimates exceed E3. |
| 2026-12-04 10:37-10:40 | Aggregated paired statistics and packaged three checkpoints. | `docs/results/E4_multiseed_summary.json`, `artifacts/rerankers/e4_hard_negatives/`. |
| 2026-12-04 10:40 | Re-ran all tests after E4 changes. | 14 tests passed in 7.613 s. |

E4 multiseed conclusion:

- Test T2I R@1 mean: 72.3400 versus 72.0533 for E3.
- Test I2T R@1 mean: 88.0000 versus 87.4667 for E3.
- Test macro recall mean: 90.7778 versus 90.5222 for E3.
- The direction is positive for every seed, but paired 95% intervals against E3
  cross zero. E4 is robust over E1, while the relative E4-E3 advantage is not
  statistically conclusive with three seeds.

## 10. E5 residual fusion

| Time | Work | Evidence / decision |
|---|---|---|
| 2026-12-04 10:45 | Re-opened E4 handoff under the new task sandbox. | Old E4 directory is readable but no longer writable by the current identity. |
| 2026-12-04 10:48-10:55 | Created a writable local Git clone and linked archived runtime/data/cache assets. | New authoritative directory: `D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`; migration details in `PROJECT_LOCATION.md`. |
| 2026-12-04 10:56-11:05 | Implemented per-query z-score residual fusion and focused tests. | `src/cn_clip_fusion/e5.py`, three E5 unit tests. |
| 2026-12-04 11:06-11:15 | Evaluated lambda grid on validation only for three seeds. | Selected lambda 0.20; validation macro recall 88.1456 -> 88.3211. |
| 2026-12-04 11:16-11:20 | Evaluated the fixed lambda on valid/test for seeds 42/43/44. | Test T2I R@1 mean 72.7733; I2T R@1 mean 88.1667. |
| 2026-12-04 11:20-11:25 | Generated single-seed, multiseed and fusion-config artifacts. | `docs/results/E5_*.json`, `artifacts/fusion/e5_residual/config.json`. |
| 2026-12-04 11:25-11:40 | Re-ran complete tests and asset verification in the migrated checkout. | 21 tests passed in 9.419 s; assets and all LMDB split counts passed. |
| 2026-12-04 11:42-12:10 | Ran E5 fine-grid, direction-specific and leave-one-seed-out stability analysis. | Global weight remains 0.20; all three leave-one-seed-out folds select 0.20. |
| 2026-12-04 12:10 | Added implementation-level E5 handoff with formulas, data flow, interfaces, schemas and failure modes. | `docs/E5_HANDOFF.md`, `docs/results/E5_refinement_analysis.json`. |

E5 multiseed conclusion:

- Validation selected one shared residual weight 0.20.
- Test T2I R@1: 72.3400 -> 72.7733, paired delta +0.4333 with 95% CI
  [0.1883, 0.6784].
- Test I2T R@1: 88.0000 -> 88.1667, paired delta +0.1667 with 95% CI
  [-0.7057, 1.0391].
- Test macro recall: 90.7778 -> 90.9122, paired delta +0.1344 with 95% CI
  [-0.0102, 0.2791].
- Image-to-text R@10 remains slightly below E1 and must not be hidden.
- Fine-grid and leave-one-seed-out checks re-select the shared weight 0.20.
- Direction-specific weights add only +0.0078 validation macro recall and are not
  adopted.

## 11. E6 structured attributes

| Time | Work | Evidence / decision |
|---|---|---|
| 2026-12-04 12:10-12:18 | Implemented caption attribute extraction and standalone attribute-text encoding. | Eight categories; longest-match span blocking; four focused tests. |
| 2026-12-04 12:18 | Prepared validation-only attribute features. | 5,000 captions; coverage 94.9%; 255 fallback captions; 12.617 s. |
| 2026-12-04 12:19-12:25 | Selected beta on validation for all three seeds. | Beta=0 selected; beta=0.05 macro recall 88.3144 versus 88.3211 for E5. |
| 2026-12-04 12:25 | Stopped before test preparation/evaluation. | Rejected E6 is exactly E5 at beta=0; test cannot inform a new method decision. |
| 2026-12-04 12:26 | Recorded negative-result summary and detailed handoff. | `docs/results/E6_summary.json`, `docs/E6_HANDOFF.md`; commit `29cb9d0`. |
| 2026-12-04 15:50 | Added closeout runbook, rank analysis and machine-readable validation. | Closeout handoff commit `8a40f3e`. |

E6 conclusion:

- Attribute coverage is high, but the extracted phrase signal is not reliably
  discriminative against an already strong E5 Top-50 ranking.
- At beta=0.05, image-to-text direction score improves while text-to-image loses
  more; the combined macro recall decreases.
- Every nonzero beta tested reduces three-seed validation macro recall.
- E5 remains the primary method. E6 has no test metrics by design.

## 12. Closeout validation

| Time | Work | Evidence / decision |
|---|---|---|
| 2026-12-04 15:42-15:46 | Added fixed-model test rank-change analysis. | Seed-42 E5: T2I 746 improved/465 worsened; I2T 79 improved/49 worsened. |
| 2026-12-04 15:47 | Added closeout machine-readable validation and tests. | Required files, JSON, Markdown links, semantics and rank tests. |
| 2026-12-04 15:48 | Re-ran complete regression suite. | 23 tests passed in 8.610 s. |
| 2026-12-04 15:49 | Ran closeout consistency validation. | Required files passed; 148 JSON files parsed; all project links present. |
| 2026-12-04 15:50 | Wrote end-to-end runbook with commands, results and file locations. | `docs/CLOSEOUT_RUNBOOK.md`, `docs/E5_ERROR_ANALYSIS.md`. |
| 2026-12-04 16:10-16:18 | Reorganized repository presentation to match the existing VQA project style while preserving the stronger source structure. | Root README, requirements, contribution template, proposal PDF, results CSV and comparison chart. |
| 2026-12-04 16:38-16:52 | Created `replica15/CN-CLIP-Fusion` as a private repository and pushed all history. | Remote and local both at `0685513`; GitHub topics configured. |

Closeout conclusion:

- E5 remains the primary method.
- E6 remains a rejected validation-only negative result.
- Fixed-model rank analysis explains both gains and regressions without tuning.
- Core experiments and repository consistency checks are complete.

## 13. Current handoff state

Remaining work is presentation rather than experimentation:

1. Prepare the final course report.
2. Prepare defense/demo material.
3. Use independent qualitative examples without changing E5 lambda or rerunning
   test-driven model selection.
4. Preserve `docs/CLOSEOUT_RUNBOOK.md`, `docs/E5_HANDOFF.md` and
   `docs/E6_HANDOFF.md` as the technical source of truth.

## 14. Handoff documentation upgrade




| Time | Work | Evidence |
|---|---|---|
| 23:04 | Replaced the summary-only handoff with a structured status entry point. | `PROJECT_STATUS.md` now includes location, results, assets, commands, limits and Git history. |
| 23:04 | Added a chronological record from project selection through E3 multi-seed replication. | `docs/PROJECT_TIMELINE.md`. |
| 23:04 | Added a code/result index for every experiment and a documented E3 preparation command. | `docs/EXPERIMENT_INDEX.md`, `scripts/prepare_e3.py`. |
| 23:10 | Added E3 seed-43/44 checkpoints and aggregate confidence intervals. | Commit `4a9a141`. |
| 2026-12-04 10:40 | Added E4 reports, seed results, checkpoint notes, status, index, timeline and verification updates. | E4 handoff commit `d42d7bd`. |
| 2026-12-04 11:40 | Added E5 reports, migration notes, result summaries and validation records. | E5 handoff commit `82202e0`. |
| 2026-12-04 12:10 | Added fine-grid stability evidence and implementation-level E5 handoff. | E5 refinement handoff commit `a5d0a07`. |
