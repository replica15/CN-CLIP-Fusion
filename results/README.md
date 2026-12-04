# Results

这份目录提供人工可读的最终结果概览；逐种子、逐 checkpoint 的机器可读 JSON
保存在 `docs/results/`。

## Files

- `experiments_summary.csv`: E0-E6 最终实验对比表
- `metrics_comparison.png`: R@1 对比图

## Current conclusion

- 主方法：E5 残差融合，`z(E4) + 0.20 * z(E1)`
- Three-seed test R@1:
  - Text-to-image: 72.7733
  - Image-to-text: 88.1667
- Bidirectional macro recall: 90.9122
- E6 attribute residual was rejected on validation; test was not evaluated.

Detailed evidence:

- `docs/results/E5_multiseed_summary.json`
- `docs/results/E5_error_analysis.json`
- `docs/results/CLOSEOUT_validation.json`
