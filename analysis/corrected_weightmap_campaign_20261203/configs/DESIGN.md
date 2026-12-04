# Matched corrected weight-map campaign

Budget 8–10 hours. One idle RTX 5090 (32 GB), free disk about 254 GiB. Museum priority is A/B/D/E. Three new downstream chains estimated at 3 × 2.2 hours using Museum's 4.38 hours for two fresh Stage 3/4 chains. Add two Stage 2 fits, reused controls, scoring, and reporting. Start A and shared DE Stage 2, complete A, then D and E. The original queue prioritized A/B/D/E. The continuation completed E and then C on the same protocol. The campaign covers Museum only. Keep 30,000 nominal iterations, Adam, adaptive density, seed 0, ordered 263 cameras, 37 verified held-out excluding 00097. Original Turbo, AdaIN, seed 42, and identical raster settings. No Git push.

A uses current W_s, B uses cumulative W mean, C uses cumulative W mean and complements the prior W mean on the LR grid for both unnormalized weighted L1 and SSIM. D clips prior mean plus current; E clips sum. Floor-indexed nearest alignment to current map grid, then loss raster, with float64 accumulation for averages and sums. Stage 1 shared; Stage 2 common corrected target, parent, proxy map and initializer. D/E Stage 2 identical. The archived corrected Museum C lineage from the padding study actually uses cumulative B under these labels; reuse it as B, never as current A. Stage 3 and 4 are independent per arm except exact parent identity verified by hash. D/E share the Stage 2 parent, so Stage 3 targets, LR inputs and original maps are common. Stage 4 becomes independent. Keep each stage's own original historical formulas, loss coefficients gamma .4 and DSSIM .2, and source snapshots. Training sees no native HR oracle.

Dependency graph:
```text
corrected stage 1 (A=B=C=D=E, reuse)
  └─ shared corrected Stage 2 inputs and W2 (reuse)
      ├─ A2 → A3 (own SR/LR/maps) → A4 (own SR/LR/maps)
      ├─ B2 → B3 → B4 (all verified reuse)
      ├─ C2 (weighted LR) → C3 → C4
      └─ DE2 → shared Stage 3 input and W3
          ├─ D3 → D4 (own SR/LR/maps)
          └─ E3 → E4 (own SR/LR/maps)
```
