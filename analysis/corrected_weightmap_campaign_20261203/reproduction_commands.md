# Reproduce the corrected Museum campaign

The commands below require the Museum host archive at its recorded paths. A fresh Git checkout contains the research code, results and selected figures. For GPU reproduction, restore the archived data and input manifests, original map tensors, corrected Stage 1 and B chain, transformed trainer snapshots, StableSR source/configuration and Turbo, VQGAN and OpenCLIP weights listed through the [run manifest](results/manifest.json). The authenticated production trainer and loss utility must match the two SHA-256 values in [the training adapter](../../experiments/dual_weight_v1/train.py). The commit includes the authenticated source pair. The archived runs use an 11-pixel SSIM window, sigma 1.5, and unnormalized weights.

Dependencies include the host's Python 3.10 SplatSuRe and StableSR Conda environments, PyTorch/CUDA and compiled Gaussian rasterization extensions, Pillow, NumPy, SciPy, and the repository's AlexNet LPIPS evaluation dependencies. Use the original Turbo inference settings saved in the generation commands. Run the following on an isolated reproduction copy with the archived prerequisites present and fresh campaign output paths. Keep only one GPU worker active.

```bash
cd /home/guest-user/SplatSuRe
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
p=/home/guest-user/miniconda3/envs/splatsure-sm120/bin/python
e=experiments/corrected_weightmap_campaign_20261203
a=analysis/corrected_weightmap_campaign_20261203
mkdir -p "$e/logs" "$a/logs"
"$p" -B "$e/campaign.py" preflight
bash "$e/run.sh" '2 A' '2 DE' '3 A' '4 A' '3 D' '4 D' '3 E' '4 E' '2 C' '3 C' '4 C' > "$e/logs/driver.log" 2>&1
"$p" -B "$a/archived_maps.py"
"$p" -B "$a/manifest.py"
"$p" -B "$a/present.py"
```

Stages 2–4 of B and shared Stage 1 are verified archive inputs. C has complementary weighting on both LR L1 and LR SSIM. D/E share Stage 2 and the Stage 3 supervision and proxy maps. Stage 4 uses each arm's own parent. The driver renders and scores each stage, then refreshes the tables and figures.

The paired StableSR runner lives at `experiments/museum_padding_validation_20261201/stage2_all/paired_runner.py`. The correction uses the same sampled tensor and changes only the order of the valid-canvas crop and final resize. The packaged geometry audit records raster sizes, displacements, and source hashes.

## External readiness manifest

`experiments/expanded_evaluation_20261031/continuation/render_readiness.json` is a generated host-specific inventory of historical held-out renders and GT. Restore the original file from the Museum archive. If it is missing, restore the four input manifests, the interpretation context that authenticates their hashes, and the historical Museum renders and GT at the paths named in [the inventory generator](../../experiments/expanded_evaluation_20261031/continuation/verify_renders.py). Then run:

```bash
"$p" -B experiments/expanded_evaluation_20261031/continuation/verify_renders.py
```

The generator verifies hashes and camera-grid consistency and refuses to overwrite an existing inventory. Run `"$p" -B "$e/campaign.py" preflight --check-only` from the repository root to verify the restored archive without writing a new preflight record. The campaign uses the 37 verified views and excludes camera 00097. The Train archive is unnecessary for Museum preflight.

## GPU dependencies

- The host `simple-knn` checkout is pinned to `86710c2d4b46680c02301765dd79e465819c8f19`, matching the Git submodule. The host environment records a local extension build. Preserve the recorded CUDA/PyTorch environment when rebuilding.
- The host `fused-ssim` checkout points to `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`, while the repository pins `1272e21a282342e89537159e4bad508b19b34157`. The research environment has no importable `fused_ssim` package. Reproduce the proxy's PyTorch fallback by keeping that optional extension absent. Neither fused-SSIM revision is needed for this mode.
- The host rasterizer checkout matches the Git pin `83814a5d942991a6a201dfd84f81606bc0382579`. No GPU run was used to revalidate extension builds.

## CPU checks without the Museum archive

```bash
"$p" -B -m unittest experiments.dual_weight_v1.test_dual_weight
"$p" -B "$e/verify_formulas.py"
"$p" -B "$a/verify_padding.py"
"$p" -B "$e/campaign.py" dry-run
```
