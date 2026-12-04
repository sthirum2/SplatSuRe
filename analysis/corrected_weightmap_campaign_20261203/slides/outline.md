# Corrected StableSR weight-map comparison

## 1. Methods

![Weight-map formulation and shared dependencies](01_methods.png)

The crop-before-resize correction applies at Stages 1 and 2. Show the SR formula and both LR terms for each arm. Stage 1 is common, D/E share Stage 2, and their Stage 3 target inputs are identical.

## 2. Held-out Museum scores

![Stage-by-stage Museum scores](02_quantitative.png)

Compare within a stage on the same 37 cameras, excluding 00097. The larger rasters at later stages change the difficulty and scale of the reported error metrics. The table labels reused arms and omits unfinished results.

## 3. Native-resolution visual evidence

![Final-stage GT and reconstruction crops](03_visual_findings.png)

Use the [camera and crop selection record](../visuals/selection.json) to open full-resolution reconstructions, absolute errors, and signed error maps. Compare thin structures against the GT and look for edge recovery, tone changes, and regressions before recommending a follow-up.
