# Fit provenance, cost and clipping

Time is recorded in seconds for each artifact-producing job. Reused jobs carry their archived timings. The totals count newly executed jobs once. Stage 3 E reuses the Stage 3 D generation and proxy jobs. Effective-map pixel fractions are pooled across all 263 training cameras.

| Stage | Arm | Fit | SR training | Proxy training | StableSR | Map extraction | Render | Weight=1 | Raw weight>1 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | shared | reused | 408.88 | — | — | — | 16.40 | — | — |
| 2 | B | reused | — | 871.85 | — | 39.25 | 31.03 | — | — |
| 2 | A | new | 479.68 | — | — | — | 33.59 | 0.14% | — |
| 2 | D/E | new | 531.13 | — | — | — | 34.25 | 7.23% | 7.23% |
| 2 | C | new | 399.61 | — | — | — | 32.96 | 0.01% | 0.00% |
| 3 | B | reused | 800.88 | 1210.54 | 288.56 | 56.27 | 106.27 | — | — |
| 3 | A | new | 796.24 | 1199.46 | 288.55 | 55.81 | 105.94 | 0.19% | 0.00% |
| 3 | C | new | 669.24 | 1216.11 | 289.00 | 56.87 | 104.71 | 0.00% | 0.00% |
| 3 | D | new | 851.70 | 1237.47 | 289.55 | 57.92 | 106.59 | 7.49% | 7.49% |
| 3 | E | new | 892.71 | shared D | shared D | shared D | 106.87 | 13.35% | 13.35% |
| 4 | B | reused | 2065.17 | 2169.82 | 876.89 | 100.57 | 359.00 | — | — |
| 4 | A | new | 2058.04 | 2178.93 | 876.93 | 99.05 | 359.57 | 0.19% | 0.00% |
| 4 | C | new | 1733.01 | 2196.35 | 876.37 | 99.62 | 355.47 | 0.00% | 0.00% |
| 4 | D | new | 2140.79 | 2224.36 | 882.77 | 101.46 | 357.23 | 7.80% | 7.80% |
| 4 | E | new | 2232.13 | 2232.85 | 877.85 | 101.87 | 358.11 | 18.19% | 18.19% |

New job totals in hours

- training 3.551 h
- proxy training 3.468 h
- StableSR 1.217 h
- proxy maps 0.159 h
- render 0.543 h
