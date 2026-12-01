# E2 Top-50 BCE Reranker

- File: `final.pt`
- Size: 8,397,143 bytes
- SHA-256: `ad843ea21a9c812c57c1b326d0d50217f679220464df40e1e7a30cc0c0e4331c`
- Selected checkpoint: step 15,000
- Input: `[image; text; image*text; abs(image-text)]`, 2,048 dimensions
- Architecture: gated two-layer MLP, hidden size 512
- Training: 23,300 steps / 100 epochs, batch 128 images, 10 negatives per positive
- Trainable parameters: 2,098,689

The adapter is retained for E3-E6 comparisons and for later residual-fusion
experiments. Direct score replacement with this reranker was mixed on test data.
