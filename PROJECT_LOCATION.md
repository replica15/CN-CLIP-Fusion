# Project Location

## Authoritative current location

`D:/codex file/2026-12-01/new-chat-3/outputs/CN-CLIP-Fusion`

All commands, scripts, experiments, Git operations and future handoffs must use
this directory unless the project is explicitly migrated again.

## Previous location

`D:/harness workspace/01_Coursework/Multimodal_Information_Processing/CN-CLIP-Fusion`

The previous location is retained for recovery and contains the original data
archive. It is not the active project directory because its ACL does not permit the
current sandbox to refresh write permissions.

## Migration rule

If the directory changes again:

1. Record the old and new absolute paths in this file.
2. Update `PROJECT_STATUS.md`, `README.md` and all result documents on the same day.
3. Verify `sys.prefix` points to the project-local `.venv`.
4. Run `scripts/check_assets.py` and `scripts/run_smoke_tests.py`.
5. Confirm `git status --short --branch` before continuing experiments.

## Current project structure markers

- Git branch: `main`
- Environment: `.venv/Scripts/python.exe`
- Data: `datasets/Flickr30k-CN`
- Official code: `code/vendor/Chinese-CLIP`
- Weight: `pretrained_weights/chinese-clip-vit-b16/clip_cn_vit-b-16.pt`
- E0 metrics: `docs/results/E0_test_metrics.json`
