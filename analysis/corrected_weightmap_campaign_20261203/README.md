# Corrected SplatSuRe weight-map campaign

Museum reconstruction with the verified crop-before-resize StableSR correction at Stages 1 and 2. Stages 3 and 4 retain their validated preprocessing. All training is native-free. The 37-camera evaluation excludes 00097 and uses the same GT raster and AlexNet LPIPS for each same-stage comparison.

The prior Museum padding study labeled its corrected chain C. Its actual SR loss used cumulative average and unweighted LR, so it is B here. The prior Train corrected chain uses current-stage A and is a compatible reference for any subsequent Train campaign. The new Museum A and B differ in their loss maps at Stage 2 and in downstream supervision derived from their respective parents. The Stage 3 D/E comparison shares the same corrected Stage 2 parent, so it isolates the effective SR map at that stage. Stage 4 D and E have independent parents and targets.

- [Design and dependency graph](configs/DESIGN.md)
- [Stage-by-stage results](results/report_tables.md)
- [Per-camera scores, timings, checkpoint records and improvement counts](results/campaign.json)
- [Per-camera improvement counts](results/paired_counts.md)
- [GPU job runtimes and clipping](results/runtime_and_clipping.md)
- [Checkpoint and source manifest](results/manifest.json)
- [Reproduction commands](reproduction_commands.md)
- [Slide outline](slides/outline.md)

Earlier historical weight-map results used a different alignment and a fixed downstream parent for the strength comparison. They provide context for observed effect sizes. The completed progressive comparison measures the total weight formulation and its downstream consequences.

## Final findings

The crop-before-resize change is an implementation fix. In the original Stage 2 path, StableSR resized the reflected inference canvas from 928 × 544 to 493 × 289 and then sliced against the larger 922 × 512 prepad limits. The slice left the reflected bottom strip in the result and displaced the mid-frame sampling grid by about 9 target pixels vertically. The paired runner crops to the valid canvas before resizing to the same 493 × 289 output. The fix applies at Stages 1 and 2. Stages 3 and 4 retain the validated historical preprocessing.

E had the best final SSIM (0.591119) and LPIPS (0.418800). Compared with A, E lowered mean LPIPS by 4.11% and improved LPIPS on 35 of 37 views. B led PSNR (19.152483 dB) and D led Sobel MAE (0.014227). E used 1,085,394 Gaussians, 38.85% more than A's 781,737. The single-scene comparison uses adaptive capacity and independent downstream targets, so it cannot isolate the effects of Gaussian count or establish recovery of fine repeated structures. The paired results include tone and border regressions.

- [Final Stage 4 metrics and paired comparisons](results/final_comparison.md)
- [Stained glass, camera 00273](visuals/stained_glass_00273/matched_board.png)
- [Structural detail, camera 00193](visuals/detail_improvement_00193/matched_board.png)
- [Typical view, camera 00081](visuals/typical_00081/matched_board.png)
- [D regression, camera 00289](visuals/regression_00289/matched_board.png)
- [E regression, camera 00009](visuals/E_regression_00009/matched_board.png)

The Git figures contain matched native-pixel crops. The source frame links, all frames, checkpoints, maps, targets, and logs remain on the Museum research host. The [manifest](results/manifest.json) records host paths and hashes. Its absolute paths refer to the recorded run.
