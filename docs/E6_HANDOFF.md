# E6 Implementation Handoff

## Executive decision

- E6 status: rejected on validation.
- Selected attribute weight: 0.
- Current primary method: E5 residual fusion with lambda=0.20.
- Test split: not evaluated for E6.
- Reason: every positive beta reduced three-seed validation macro recall.

## Attribute extraction contract

`extract_attributes(text) -> dict[str, list[str]]`

The lexicon is handcrafted version `handcrafted-v1`. Matching is longest-first
inside each category. Character spans already consumed by a longer match are
blocked, preventing `粉红色` from also emitting the generic `红色`.

Categories and examples:

| Category | Example canonical values |
|---|---|
| 颜色 | 粉色, 红色, 蓝色, 黑色 |
| 场景 | 厨房, 街道, 海洋, 水面 |
| 人物 | 男人, 女人, 男孩, 女孩, 婴儿 |
| 动物 | 狗, 猫, 马, 鸟 |
| 物体 | 自行车, 摩托车, 汽车, 食物 |
| 动作 | 穿, 骑, 站, 坐, 抱, 跑 |
| 图案 | 条纹, 格子, 花纹 |
| 数量 | 两个, 三家, 数字2 |

## Structured text contract

`structured_attribute_text(text) -> (text, fallback)`

- Categories are emitted in deterministic order.
- Values are de-duplicated.
- Categories are joined by `；`.
- A caption with no category match falls back to its original text.
- Fallback is recorded per caption in the NPZ cache.

## Feature cache

`experiments/E6/{split}_attribute_text_features.npz` contains:

- `text_ids`
- `attribute_features` in float16
- `structured_texts` as JSON
- `fallback_mask`
- `coverage`
- `timing_json`

Validation preparation took 12.617 seconds and peaked at 502.6 MiB allocated /
570.0 MiB reserved on the RTX 4060.

## Scoring pipeline

```text
E4 checkpoint logits
  + E1 baseline Top-50 scores
  -> fixed E5 score
  + E1 structured-attribute similarity
  -> E6 score
```

The attribute similarity is computed within the existing Top-50 candidates. E6
does not expand candidate coverage.

## Selection protocol

1. Prepare the valid attribute cache.
2. Build one valid score bundle per E4 seed.
3. Evaluate every beta with frozen E5 lambda=0.20.
4. Select the three-seed mean macro recall maximizer.
5. Stop if beta=0 is selected.

Test preparation and evaluation are separate commands and were not run because
step 5 selected zero.

## Code map

| Responsibility | File |
|---|---|
| Lexicon, extraction and scoring | `src/cn_clip_fusion/e6.py` |
| Valid/test attribute cache preparation | `scripts/prepare_e6.py` |
| Valid-only beta selection | `scripts/select_e6_attribute.py` |
| Fixed-beta evaluation if adopted | `scripts/evaluate_e6.py` |
| Rejection summary | `scripts/summarize_e6.py` |
| Attribute and fusion tests | `tests/test_e6_attributes.py` |

## Reproduction commands

```powershell
..venvScriptspython.exe scriptsprepare_e6.py --splits valid
..venvScriptspython.exe scriptsselect_e6_attribute.py
..venvScriptspython.exe scriptssummarize_e6.py
```

Do not run test preparation for this version unless a new validation-only E6
variant selects a positive beta.

## Result interpretation

At the smallest nonzero probe:

- Beta: 0.05
- Valid macro: 88.3144
- Pure E5 macro: 88.3211
- Delta: -0.0067
- T2I direction delta: -0.0689
- I2T direction delta: +0.0556

The opposing direction effects are not balanced in favor of E6. The global
selected beta therefore remains zero.

## Failure modes

- Lexicon misses: recorded as fallback; 5.1% of valid captions.
- Overlapping synonyms: prevented with longest-first span blocking.
- Sparse attributes: the attribute embedding cannot verify that a visual
  attribute is absent.
- Duplicate semantic signal: fallback captions partially duplicate E1.
- Overfitting beta: avoided by requiring validation selection and not reading
  test after beta=0.
- Candidate ceiling: E6 cannot recover positives absent from E1 Top-50.

## Next implementation guidance

If attribute-aware reranking is revisited:

1. Build an image-side attribute classifier or zero-shot attribute prompts.
2. Calibrate attribute confidence per category.
3. Gate attribute residuals when E5 top scores are close or attributes are
   confidently detected.
4. Keep beta selection on validation and retain a beta=0 control.
5. Version the lexicon and attribute model separately.

## Git

- E6 implementation and tests: `b25243e`.
- E6 rejection results and this handoff will be listed in the E6 handoff commit.
