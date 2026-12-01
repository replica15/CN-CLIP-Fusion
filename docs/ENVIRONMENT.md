# Environment Notes

## Why the project venv was copied

The original CUDA environment at D:/ai_work/vqa-model/venv already contained
PyTorch 1.12.1+cu113 and ran the Chinese-CLIP checkpoint successfully. Copying it
avoids downloading another multi-gigabyte PyTorch build.

## Python loader adjustment

The original environment was based on Python 3.9.13 under D:/Anaconda. That base
installation cannot load its _ssl extension on this host. The copied venv keeps
all project packages but uses the closer Python 3.9.25 runtime at
D:/Anaconda/envs/DL, which has the same Python minor ABI and working OpenSSL.

The original pyvenv.cfg is retained as pyvenv.cfg.before-dl for audit.

## PEFT compatibility

PEFT 0.4.0 declares torch>=1.13.0, but the code path required for this project is
compatible with the installed torch 1.12.1+cu113. PEFT was therefore installed
with --no-deps, while accelerate and huggingface-hub were pinned separately.
Import and training compatibility must be checked in E1 before long training.
