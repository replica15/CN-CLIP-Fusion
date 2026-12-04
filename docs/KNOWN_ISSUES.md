# Known Issues and Decisions

## GitHub publication metadata

The repository presentation is ready for a private GitHub repository, but two
project metadata items remain incomplete:

- `contribution.txt` contains the confirmed GitHub owner and responsibilities but
  still needs real member names and final team assignments.
- The original project code has no project-level license. Third-party licenses are
  documented, but public redistribution should wait for a team/course licensing
  decision.

Do not make the repository public solely because the code structure is ready.

## PEFT metadata versus CUDA PyTorch

peft==0.4.0 advertises torch>=1.13.0, while this project keeps the already-verified
PyTorch 1.12.1+cu113 runtime. PEFT was installed with --no-deps and its LoRA
forward/backward path passed a smoke test on torch 1.12.1.

This means pip check reports the metadata mismatch. E1 nevertheless completed a
100-step pilot and a full 2,327-step training run on torch 1.12.1. The LoRA
adapter saved, reloaded, and evaluated successfully; peak training allocation was
2,250.8 MiB. Keep this metadata mismatch visible when recreating the environment.

## Python base runtime

The copied venv originally referenced D:/Anaconda, whose Python 3.9.13 could not
load its SSL extension on this host. The project venv now uses D:/Anaconda/envs/DL
(Python 3.9.25, same minor ABI, OpenSSL 3.0.18). All copied CUDA packages import
and run successfully. The original pyvenv.cfg is retained as
.venv/pyvenv.cfg.before-dl.

## Original course directory ACL

The original directory is owned by CodexSandboxOnline and the current sandbox token
lacks WRITE_DAC, so Codex's ACL refresh fails. This deliverable mirror is writable
and complete. To sync back, run the robocopy command in PROJECT_STATUS.md from a
terminal that has write permission on the original folder.

## Current checkout depends on archived junctions

The writable E5 checkout reuses:

- `.venv` from the E4 archive
- `datasets/Flickr30k-CN/processed` from the E4 archive
- `experiments/E0` through `experiments/E4` from the E4 archive

Deleting or moving the archive will break these junctions. The virtual
environment also has an editable `cn_clip` installation whose model configs
still resolve to the archived vendor checkout. E5 evaluation does not load the
CLIP model, but model smoke tests and future encoder work depend on this path.
A fully standalone checkout requires copying/recreating the environment and
reinstalling `code/vendor/Chinese-CLIP`.

## Gradio warnings

Gradio 4.44.1 imports and creates a Blocks object. It emits a PendingDeprecation
warning for the python-multipart import path, which does not block functionality.

## E2 training candidate coverage

The train image-to-text Top-50 recall is 91.6832%, lower than the 99.80% valid
recall because the training caption pool has 148,915 texts while each evaluation
pool has 5,000. Training therefore skips images whose captions are all outside the
Top-50. This is documented rather than hidden. E4 retained this candidate depth
and focused on rank-biased hard-negative selection; it did not test deeper
training candidates.

## E5 fixed-model error profile

The seed-42 fixed E5 analysis shows that aggregate gains still contain many
regressions:

- T2I versus E1: 746 improved, 3,789 unchanged, 465 worsened.
- T2I Top-1: 323 corrections, 163 regressions.
- I2T versus E1: 79 improved, 872 unchanged, 49 worsened.
- I2T Top-1: 48 corrections, 28 regressions.
- I2T versus E4: 26 improved, 952 unchanged, 22 worsened; Top-1 corrections 8
  versus regressions 10.

The negative seed-42 I2T comparison against E4 is why E5's I2T benefit remains
less certain even though the three-seed mean is positive. Do not describe E5 as
uniformly improving every sample.

## E6 structured-attribute rejection

E6 extracts eight handcrafted visual/text categories from each caption. Validation
coverage is 94.9%, but this is text-side coverage, not proof that the visual
attribute is present or correctly recognized in the image.

Selected beta is zero. The smallest positive probe, beta=0.05, lowers three-seed
validation macro recall from 88.3211 to 88.3144. Text-to-image direction score
decreases more than image-to-text improves. Higher beta values degrade the result
monotonically.

The test split was intentionally not prepared or evaluated for E6. Reporting an
E6 test score after selecting beta=0 would be a retrospective evaluation of a
rejected method and must not be used to reopen selection.

The handcrafted lexicon also has known limitations:

- Direct synonym matching can miss paraphrases and implicit attributes.
- There is no image-side attribute detector or absence verification.
- Fallback captions partially duplicate the E1 full-caption signal.
- Category confidence is not calibrated before fusion.

## E5 weight stability

The fine-grid global optimum is 0.20, and every leave-one-seed-out fold selects
0.20. Direction-specific weights select 0.35 for T2I and 0.20 for I2T, but the
estimated combined validation macro gain is only +0.0078 over the shared weight.
That is too small to justify an additional tuned parameter. Do not change the
shared weight based on test metrics or on this negligible direction-specific
validation difference.

## E5 evidence against E4

E5 improves the three-seed point estimates, but the statistical evidence is not
uniform:

- T2I R@1 mean delta: +0.4333, 95% CI [0.1883, 0.6784].
- I2T R@1 mean delta: +0.1667, 95% CI [-0.7057, 1.0391].
- Macro recall mean delta: +0.1344, 95% CI [-0.0102, 0.2791].

The text-to-image R@1 and MRR improvements are separated from zero. The
image-to-text R@1 and overall macro intervals cross zero. Image-to-text R@1
decreases for seed 42, and the three-seed image-to-text R@10 mean remains below
E1. Do not claim a uniform improvement over E1/E4 across every metric.

## E4 evidence against E3

E4 wins all three seed-direction R@1 comparisons over E3, but the paired 95%
confidence intervals cross zero:

- Text-to-image R@1 mean delta: +0.2867, interval [-0.5226, 1.0960].
- Image-to-text R@1 mean delta: +0.5333, interval [-0.3391, 1.4057].

The report must describe this as a consistent positive signal, not a proven
statistically significant improvement over E3. Relative to E1, E4's R@1
confidence intervals remain above the baseline.

The selected E4 checkpoints differ substantially by seed (step 200, 600 and
1,300), and the image-to-text R@10 three-seed mean is slightly below E3. Do not
claim a uniform improvement over E3 across every R@K metric.
