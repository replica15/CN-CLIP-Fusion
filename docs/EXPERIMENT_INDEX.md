# Experiment Index

## Summary

| ID | Method | Status | Key result | Detailed report |
|---|---|---|---|---|
| E0 | Chinese-CLIP ViT-B/16 zero-shot dual tower | Complete | Local reproduction within 0.60 pp R@1 of the correct official ViT-B/16 row | `docs/E0_BASELINE.md` |
| E1 | Decoupled text-side LoRA | Complete | Test T2I/I2T R@1 = 69.54 / 86.00 | `docs/E1_TEXT_LORA.md` |
| E2 | Top-50 gated MLP with pointwise BCE | Complete, negative | Direct score replacement did not improve test macro recall | `docs/E2_BCE_RERANKER.md` |
| E3 | Top-50 listwise softmax | Complete | 3-seed test T2I/I2T R@1 = 72.0533 / 87.4667 | `docs/E3_LISTWISE.md`, `docs/E3_REPLICATION.md` |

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

## Reproduction order

1. Run environment and asset checks.
2. Reproduce E0.
3. Prepare E1 image features and train/evaluate E1.
4. Prepare E2 text features and candidates, then train/evaluate E2.
5. Build the missing E3 train T2I candidates, train the selected listwise
   temperature and run valid/test evaluation.
6. Run seed 43 and seed 44 with the fixed E3 configuration.
7. Run `python scripts/summarize_e3_seeds.py`.

## Test-set discipline

- E0 test was used as a baseline report.
- E1 checkpoint selection used valid only.
- E2 checkpoint selection used valid only.
- E3 temperature and checkpoint selection used valid only.
- E3 seed replicas use one fixed configuration; test results are not used to
  choose a different model.
- E2 and E3 test evaluations were performed only after the corresponding valid
  checkpoint or temperature decision.
