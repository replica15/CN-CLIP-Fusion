# E5 Residual Fusion Configuration

- Base rerankers: E4 hard-negative checkpoints for seeds 42, 43 and 44
- Prior: E1 Top-50 dual-tower similarity
- Normalization: per-query z-score over each Top-50 candidate list
- Formula: `z(E4_reranker_logits) + 0.20 * z(E1_top50_scores)`
- Selection split: validation only
- Selection metric: mean bidirectional R@1/R@5/R@10 macro recall over seeds

## Validation

- Pure E4 macro recall: 88.1456
- E5 macro recall: 88.3211
- Delta: +0.1755

## Test

- T2I R@1: 72.3400 -> 72.7733
- I2T R@1: 88.0000 -> 88.1667
- Macro recall: 90.7778 -> 90.9122

Fine-grid and leave-one-seed-out checks also selected 0.20. Direction-specific
weights offered only +0.0078 validation macro recall and were not adopted. The
configuration is stored in `config.json`; detailed behavior is in
`docs/E5_HANDOFF.md`. E5 does not add a neural-network
checkpoint; the fusion rule is applied deterministically to E4 logits and cached
E1 Top-50 scores.

Implementation commit: `859262b`.

Result and migration handoff commit: `82202e0`.

E5 stability analysis: `7d62a54`.

E5 refinement results and detailed handoff: `a5d0a07`.
