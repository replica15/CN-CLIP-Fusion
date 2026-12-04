# Experiment Index

## Summary

| ID | Method | Status | Key result | Detailed report |
|---|---|---|---|---|
| E0 | Chinese-CLIP ViT-B/16 zero-shot dual tower | Complete | Local reproduction within 0.60 pp R@1 of the correct official ViT-B/16 row | `docs/E0_BASELINE.md` |
| E1 | Decoupled text-side LoRA | Complete | Test T2I/I2T R@1 = 69.54 / 86.00 | `docs/E1_TEXT_LORA.md` |
| E2 | Top-50 gated MLP with pointwise BCE | Complete, negative | Direct score replacement did not improve test macro recall | `docs/E2_BCE_RERANKER.md` |
| E3 | Top-50 listwise softmax | Complete | 3-seed test T2I/I2T R@1 = 72.0533 / 87.4667 | `docs/E3_LISTWISE.md`, `docs/E3_REPLICATION.md` |
| E4 | E3 initialized rank-biased hard negatives | Complete | 3-seed test T2I/I2T R@1 = 72.3400 / 88.0000 | `docs/E4_HARD_NEGATIVES.md`, `docs/E4_REPLICATION.md` |
| E5 | E4 plus E1 dual-tower residual prior | Complete | 3-seed test T2I/I2T R@1 = 72.7733 / 88.1667 | `docs/E5_RESIDUAL_FUSION.md`, `docs/E5_REPLICATION.md` |
| E6 | Structured caption attributes as residual | Complete, negative | Valid selects beta=0; test intentionally not evaluated | `docs/E6_ATTRIBUTE_FUSION.md`, `docs/E6_HANDOFF.md` |

## E0

- Entry point: `scripts/run_e0.py`
- Core code: `src/cn_clip_fusion/e0.py`
- Result: `docs/results/E0_test_metrics.json`
- Official cross-check: `docs/results/E0_official_t2i.json`, `docs/results/E0_official_i2t.json`
- Reference correction: `docs/results/E0_reference_comparison.json`
- Large caches: `experiments/E0`

## E1

- Preparation: `scripts/prepare_e1.py`
- Training: `scripts/train_e1.py`
- Checkpoint selection: `scripts/select_e1_checkpoint.py`
- Evaluation: `scripts/evaluate_e0_split.py`, `scripts/evaluate_e1.py`
- Core code: `src/cn_clip_fusion/e1.py`
- Result: `docs/results/E1_summary.json`
- Packaged adapter: `artifacts/adapters/e1_text_lora/final.pt`
- Large caches: `experiments/E1`

## E2

- Preparation: `scripts/prepare_e2.py`
- Training: `scripts/train_e2.py`
- Checkpoint selection: `scripts/select_e2_checkpoint.py`
- Evaluation: `scripts/evaluate_e2.py`
- Core code: `src/cn_clip_fusion/e2.py`
- Result: `docs/results/E2_summary.json`
- Packaged checkpoint: `artifacts/rerankers/e2_bce/final.pt`
- Large caches: `experiments/E2` and `experiments/E2/candidates`

## E3

- Preparation: `scripts/prepare_e3.py`
- Training: `scripts/train_e3.py`
- Checkpoint selection: `scripts/select_e3_checkpoint.py`
- Evaluation: `scripts/evaluate_e3.py`
- Multi-seed aggregation: `scripts/summarize_e3_seeds.py`
- Core code: `src/cn_clip_fusion/e3.py`
- Single-run result: `docs/results/E3_summary.json`
- Multi-seed result: `docs/results/E3_multiseed_summary.json`
- Seed result files: `docs/results/seeds/`
- Packaged checkpoints: `artifacts/rerankers/e3_listwise/`

## E4

- Training: `scripts/train_e4.py`
- Checkpoint selection: `scripts/select_e4_checkpoint.py`
- Evaluation: `scripts/evaluate_e4.py`
- Multiseed aggregation: `scripts/summarize_e4_seeds.py`
- Core code: `src/cn_clip_fusion/e4.py`
- Initialization: E3 seed-42 final checkpoint
- Objective: listwise softmax on all positives, 16 current hardest negatives and
  8 uniform control negatives
- Single-seed result: `docs/results/E4_summary.json`
- Multiseed result: `docs/results/E4_multiseed_summary.json`
- Selection: `docs/results/E4_selection.json`
- Seed result files: `docs/results/seeds/E4_seed*_{valid,test,selection}.json`
- Packaged checkpoints: `artifacts/rerankers/e4_hard_negatives/`
- Interpretation: E4 is positive over E1 and positive versus E3 for every seed's
  R@1 point estimates; paired E4-minus-E3 intervals still cross zero.

## E5

- Weight selection: `scripts/select_e5_residual.py`
- Fixed-weight evaluation: `scripts/evaluate_e5.py`
- Multiseed aggregation: `scripts/summarize_e5_seeds.py`
- Fine-grid stability analysis: `scripts/analyze_e5_stability.py`
- Core code: `src/cn_clip_fusion/e5.py`
- Formula: `z(E4_reranker_logits) + 0.20 * z(E1_Top50_scores)`
- Normalization: independent per-query z-score over each Top-50 list
- Selection: `docs/results/E5_selection.json`
- Single-seed result: `docs/results/E5_summary.json`
- Multiseed result: `docs/results/E5_multiseed_summary.json`
- Seed result files: `docs/results/seeds/E5_seed*_{valid,test}_metrics.json`
- Fine-grid selection: `docs/results/E5_refinement_selection.json`
- Stability analysis: `docs/results/E5_refinement_analysis.json`
- Fusion config: `artifacts/fusion/e5_residual/config.json`
- Detailed handoff: `docs/E5_HANDOFF.md`
- Interpretation: T2I R@1/MRR improvements against E4 are statistically separated
  from zero; I2T R@1 and overall macro intervals still cross zero.
- Stability: fine-grid selection and all three leave-one-seed-out folds choose
  0.20; direction-specific tuning adds only +0.0078 validation macro recall and
  is intentionally not adopted.

## E6

- Attribute cache preparation: `scripts/prepare_e6.py`
- Valid-only weight selection: `scripts/select_e6_attribute.py`
- Conditional fixed-weight evaluation: `scripts/evaluate_e6.py`
- Negative-result summary: `scripts/summarize_e6.py`
- Core code: `src/cn_clip_fusion/e6.py`
- Lexicon version: `handcrafted-v1`
- Categories: color, scene, person, animal, object, action, pattern, quantity
- Validation coverage: 94.9%
- Selection: `docs/results/E6_selection.json`
- Negative-result summary: `docs/results/E6_summary.json`
- Rejected config: `artifacts/fusion/e6_attributes/config.json`
- Detailed handoff: `docs/E6_HANDOFF.md`
- Interpretation: every positive beta reduces three-seed validation macro recall;
  beta=0 is selected and E6 reduces to E5. Test is intentionally untouched.

## Closeout validation

- Rank and error analysis: `scripts/analyze_e5_errors.py`
- Rank-summary core: `src/cn_clip_fusion/closeout.py`
- Full validation: `scripts/finalize_closeout.py`
- E5 rank report: `docs/E5_ERROR_ANALYSIS.md`
- E5 rank data: `docs/results/E5_error_analysis.json`
- Closeout machine-readable checks: `docs/results/CLOSEOUT_validation.json`
- End-to-end runbook: `docs/CLOSEOUT_RUNBOOK.md`
- Curated results table: `results/experiments_summary.csv`
- Retrieval progress chart: `results/metrics_comparison.png`
- Source proposal PDF: `docs/CN-CLIP-Fusion_V2_Proposal.pdf`
- Scope: fixed primary E5 seed-42 evaluation and repository consistency checks; no
  model or hyperparameter selection.

## Reproduction order

1. Run environment and asset checks.
2. Reproduce E0.
3. Prepare E1 image features and train/evaluate E1.
4. Prepare E2 text features and candidates, then train/evaluate E2.
5. Build the missing E3 train T2I candidates, train the selected listwise
   temperature and run valid/test evaluation.
6. Run seed 43 and seed 44 with the fixed E3 configuration.
7. Run `python scripts/summarize_e3_seeds.py`.
8. Initialize E4 from the E3 seed-42 final checkpoint and train seeds 42/43/44
   with the fixed hard-negative configuration.
9. Select each E4 checkpoint on valid, evaluate the fixed checkpoints, and run
   `python scripts/summarize_e4_seeds.py`.

## Test-set discipline

- E0 test was used as a baseline report.
- E1 checkpoint selection used valid only.
- E2 checkpoint selection used valid only.
- E3 temperature and checkpoint selection used valid only.
- E3 seed replicas use one fixed configuration; test results are not used to
  choose a different model.
- E2 and E3 test evaluations were performed only after the corresponding valid
  checkpoint or temperature decision.
- E4 ranks hard negatives with detached current-model logits during training.
  Validation selects each seed's checkpoint; test results do not alter sampling
  counts, learning rate or initialization.
- E5 evaluates the full lambda grid on valid only. The shared weight is fixed in
  `E5_selection.json` before any E5 test result is written.
- E6 selects beta on valid and stops before test when beta=0 is chosen. A
  rejected E6 variant must not receive a retrospective test report.
