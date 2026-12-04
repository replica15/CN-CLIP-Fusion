# E6 Structured-Attribute Fusion

- Status: **rejected**
- Selected attribute weight: **0**
- Primary method remains E5 with residual weight 0.20
- Valid attribute coverage: 94.9%
- Validation macro at beta=0: 88.3211
- Best nonzero beta: 0.05
- Validation macro at beta=0.05: 88.3144
- Delta: -0.0067
- Test evaluated: no

E6 is retained as an explainable negative experiment. Attributes slightly helped
image-to-text direction score at beta=0.05 but lost more in text-to-image, with a
negative three-seed combined result.

See `docs/E6_ATTRIBUTE_FUSION.md` and `docs/E6_HANDOFF.md`.

Implementation commit: `b25243e`.

Rejection results and handoff commit: `29cb9d0`.
