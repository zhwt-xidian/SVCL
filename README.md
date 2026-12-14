# Spectral–Visual Continuity Learning (SVCL)

Reference implementation for **Beyond Local References: Spectral–Visual Continuity Learning for Few-Shot Open-Legend Hyperspectral Mapping**.

SVCL trains a spectral encoder using same-pixel perturbations and cross-location positives. A spatially calibrated negative mask and a spectral–visual mutual nearest-neighbor graph then supervise the dual-head discriminant for classification and rejection.

## Setup

Use Python 3.10 or newer. Install a PyTorch build compatible with your CUDA version for GPU runs, then install the remaining dependencies.

```sh
python -m pip install -r requirements.txt
```

Run the commands below from the directory that contains this README. Obtain the original hyperspectral cubes and label maps from their data providers. Place their MATLAB files in a single directory. The expected filenames for all 15 scenes are listed in [svcl/data.py](svcl/data.py). Files that provide both the cube and labels can appear once.

Obtain the two official [DINOv3](https://github.com/facebookresearch/dinov3) ViT-L/16 checkpoints pretrained on **LVD-1689M** and **SAT-493M**. Each argument below points to a local Transformers-format directory containing model weights, `config.json`, and `preprocessor_config.json`.

## Extract visual features

```sh
python -m svcl extract --data-root data --token-root tokens --lvd models/dinov3-vitl16-pretrain-lvd1689m --sat models/dinov3-vitl16-pretrain-sat493m --scenes Salinas --device cuda
```

Each scene produces two 64-dimensional PCA token grids in `tokens/<scene>/lvd.npz` and `tokens/<scene>/sat.npz`. Grids extracted with the same scene band mapping, checkpoints, and preprocessing can be reused. Large scenes require substantial RAM and GPU memory. Select one scene at a time for initial checks.

## Train and evaluate

```sh
python -m svcl run --data-root data --token-root tokens --scenes Salinas --out results --device cuda --save-scene-scores
```

Omit `--scenes` in both commands to process all 15 scenes. Training defaults to seeds 0, 1, and 2, ten references per known class, and up to 4,000 unlabeled pixels per seed in stage two. In stage one, the encoder samples anchors from up to 200,000 nonzero spectra across the scene. The split protocol uses a 4 × 4 checkerboard and a seven-pixel buffer between the reference blocks and evaluation pixels. The unlabeled pool is drawn from the entire scene excluding the labeled references. Evaluation labels are used to define the benchmark splits and compute metrics. Training uses only the selected reference labels and unlabeled observations.

Each run writes per-seed evaluation arrays and diagnostics. `summary.json` reports the mean over seeds per scene, then the mean across scenes. Metrics are fractions on [0, 1]. Far CA at 10% FPR is the fraction of far-group known pixels that are both correctly classified and accepted at a 10% out-of-legend false acceptance rate. The far group is the top fifth by minimum spectral angle to a same-class reference. The metric interpolates across tied scores at the operating point.

For an installation check with existing token grids, add `--device cpu --seeds 0 --stage1-steps 2 --stage1-batch 32 --stage2-steps 2`. These settings are for a smoke test.

## Generate an open-legend map

```sh
python -m svcl map --scores results/Salinas/seed_0_scene_scores.npz --threshold 0.5 --out results/Salinas/seed_0_map.npz
```

The two heads supply the candidate known class and the acceptance score, respectively. The map writes original dataset class IDs for accepted pixels and 0 for rejected pixels. The threshold above is an example. Choose a threshold appropriate to the application using separate calibration data when available.

## Distribution

This package contains the SVCL implementation. Comparison implementations, pretrained weights, benchmark datasets, and experimental outputs are separate. The project license is pending author selection before public release. External assets retain their providers' terms.
