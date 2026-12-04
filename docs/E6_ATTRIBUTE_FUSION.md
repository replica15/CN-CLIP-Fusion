# E6 Structured-Attribute Fusion

## Position

All E6 commands run from:

`D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`

## Status

E6 is **complete as a rejected experiment**.

The validation-only selection chose attribute weight `beta=0`. Therefore E6
reduces exactly to E5 and the test split was intentionally not evaluated.

This is a valid negative result: handcrafted structured attributes are explainable
but too sparse and noisy to improve the already strong E5 ranking at the retrieval
level.

## Method

For each caption independently, E6 extracts canonical values from:

- color
- scene
- person
- animal
- object
- action
- pattern
- quantity

Example caption:

```text
一个粉红色条纹的婴儿穿着蓝色裤子。
```

Structured text:

```text
颜色:粉色 蓝色；人物:婴儿；动作:穿；图案:条纹
```

The structured text is encoded by the fixed E1 text LoRA. Its image similarity is
used as a second residual:

```text
E5 = z(E4) + 0.20 * z(E1_full_caption)
E6 = z(E5) + beta * z(E1_structured_attributes)
```

All normalization is performed independently within each Top-50 list.

## Attribute coverage

Validation captions with at least one extracted category:

- Covered: 4,745 / 5,000
- Coverage: **94.9%**
- Fallback to original caption: 255 / 5,000

Fallback captions still encode the original text, but they are recorded
explicitly instead of being hidden.

## Validation selection

The evaluated beta grid was:

```text
0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00
```

| Beta | Three-seed valid macro recall | Delta vs E5 |
|---:|---:|---:|
| **0.00** | **88.3211** | **0.0000** |
| 0.05 | 88.3144 | -0.0067 |
| 0.10 | 88.2222 | -0.0989 |
| 0.20 | 88.0522 | -0.2689 |
| 0.30 | 87.6178 | -0.7033 |
| 0.50 | 86.6467 | -1.6744 |
| 0.75 | 85.1300 | -3.1911 |
| 1.00 | 82.9956 | -5.3255 |

The nonzero curve is monotonic after the lowest probe. There is no stable local
peak that would justify an attribute weight.

## Why beta=0.05 remains negative

At beta=0.05:

- Text-to-image direction score: 82.4400 versus 82.5089 for E5.
- Image-to-text direction score: 94.1889 versus 94.1333 for E5.
- Combined macro recall: 88.3144 versus 88.3211 for E5.

The attribute signal slightly helps image-to-text but loses more in text-to-image.
The seed-level macro deltas are mixed:

| Seed | Macro delta at beta=0.05 |
|---:|---:|
| 42 | -0.0700 |
| 43 | +0.0167 |
| 44 | +0.0333 |

The positive gains in two seeds are smaller than the seed-42 loss and the
three-seed mean is negative.

## Interpretation

The negative result is useful:

1. Top-50 candidates are already selected and ranked by a strong text-image
   model; sparse handcrafted attributes do not add enough discriminative
   information.
2. The attribute signal has no image-side attribute detector. It compares a
   canonical attribute phrase with the Chinese-CLIP image embedding, which can
   reward general visual semantics without verifying the exact attribute.
3. Equal residual weighting ignores attribute confidence and coverage within a
   query list.
4. A future attribute model would need calibrated image-side attribute evidence
   or gating by uncertainty, not a stronger global residual.

## Consequences

- E5 remains the current main method.
- No E6 checkpoint is needed because no additional model is trained.
- E6 has no test metrics; reporting E6 test scores would require deliberately
  evaluating a rejected beta after selection.
- The rejection config is stored under `artifacts/fusion/e6_attributes/`.

## Artifacts

- Selection curve: `docs/results/E6_selection.json`
- Structured summary: `docs/results/E6_summary.json`
- Rejection config: `artifacts/fusion/e6_attributes/config.json`
- Detailed implementation handoff: `docs/E6_HANDOFF.md`
