# E1 Text LoRA Adapter

- File: `final.pt`
- Size: 1,196,117 bytes
- SHA-256: `68ff147f4222e8342a00c04e918bf4e61c277a0e973a8e8ba73d5f43b7cefb58`
- Base model: Chinese-CLIP ViT-B/16
- Target modules: BERT `query` and `value`
- LoRA rank / alpha / dropout: 8 / 16 / 0.05
- Training: 2,327 steps, one epoch, batch 64
- Validation-selected checkpoint: `final.pt`

Load with `scripts/evaluate_e1.py` after preparing or reusing the image feature
caches described in `docs/E1_TEXT_LORA.md`.
