# Project Location

## Authoritative current location

`D:/codex file/2026-12-04/new-chat/outputs/CN-CLIP-Fusion`

This is a writable local Git clone of the E4 handoff. All scripts, experiments,
results, documentation and future commits must use this directory.

## Archived writable-at-creation location

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

This directory contains the complete E0-E4 history and large ignored assets. Its
Windows ACL belongs to a previous sandbox identity, so the current sandbox can
read but cannot write it. It is retained as the recovery source.

## Original course directory

`D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion`

This is the original coursework directory. It remains outside the active workflow
because its ACL also prevents the current sandbox from refreshing write access.

## Asset reuse in the current checkout

The new checkout is intentionally sparse for large assets:

- `.venv` is a directory junction to the archived project environment.
- `datasets/Flickr30k-CN/processed` is a junction to the archived processed data.
- `experiments/E0` through `experiments/E4` are junctions to archived caches.
- The ViT-B/16 weight and Flickr30k-CN archive were copied into the new checkout.
- E5 outputs under `experiments/E5` are local and writable.

Changing or deleting the archived directory would break these junctions. If the
checkout must become independent, copy the junction targets into the new project
and verify their hashes before removing the archive dependency.

The editable `cn_clip` package in the reused virtual environment still points to
the archived vendor checkout. The smoke test therefore loads model configuration
files from the archived path even when invoked from this authoritative directory.
E5 fusion itself only uses cached E1/E2 features and E4 checkpoints, but a fully
portable environment still requires reinstalling the local vendor package.

## Migration rule

If the directory changes again:

1. Record both old and new absolute paths in this file.
2. Update `PROJECT_STATUS.md`, `README.md` and result documents on the same day.
3. Verify `sys.prefix` points through the project-local `.venv`.
4. Verify linked data/cache targets still exist.
5. Run `scripts/check_assets.py` and `scripts/run_smoke_tests.py`.
6. Confirm `git status --short --branch` before continuing experiments.

## Current markers

- Git branch: `main`
- GitHub remote: `https://github.com/replica15/CN-CLIP-Fusion.git` (Private)
- Environment: `.venv/Scripts/python.exe`
- Data: `datasets/Flickr30k-CN`
- Official code: `code/vendor/Chinese-CLIP`
- Weight: `pretrained_weights/chinese-clip-vit-b16/clip_cn_vit-b-16.pt`
- Current fusion: `artifacts/fusion/e5_residual/config.json`
- E6 rejected config: `artifacts/fusion/e6_attributes/config.json`
- Closeout runbook: `docs/CLOSEOUT_RUNBOOK.md`
- Closeout validation: `docs/results/CLOSEOUT_validation.json`
- Curated results: `results/experiments_summary.csv`, `results/metrics_comparison.png`
- Source proposal: `docs/CN-CLIP-Fusion_V2_Proposal.pdf`
- E5 metrics: `docs/results/E5_test_metrics.json`
