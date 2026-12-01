# E3 Listwise Softmax Reranker

- File: `final.pt`
- Size: 8,397,143 bytes
- SHA-256: `886d4dba9c4447fec646f34513d185dee4dd6f1d3b6f19ecaee4d4d976432855`
- Seed: 42
- Selected configuration: `tau=0.10`, final checkpoint
- Input: `[image; text; image*text; abs(image-text)]`, 2,048 dimensions
- Architecture: gated two-layer MLP, hidden size 512
- Training: 2,800 listwise steps, 20 epochs, 1,024 groups per step
- Trainable parameters: 2,098,689
- Training time: 494.427 seconds
- Peak allocated VRAM: 1,059.5 MiB

The reranker uses complete 50-candidate lists and explicit bidirectional candidate
groups, replacing the pointwise BCE objective used by E2.

## Multi-seed replicas

- `seed_43.pt`
  - SHA-256: `2a2c56ab603e0bafcead4ae622a6e602ae998a94df1d2350f17d066bd5815c`
- `seed_44.pt`
  - SHA-256: `883d29672ae21e276bbbbf6d87114aae5cf3ac5ce780cdf4dc99475818e13467`
