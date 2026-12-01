# Known Issues and Decisions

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

## Gradio warnings

Gradio 4.44.1 imports and creates a Blocks object. It emits a PendingDeprecation
warning for the python-multipart import path, which does not block functionality.
