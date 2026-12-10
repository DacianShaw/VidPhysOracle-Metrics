# VidPhysOracle-Metrics

Reference-based physical evaluation metrics for [**VidPhysOracle**](https://github.com/syh555/VidPhysOracle) ([arXiv:2612.11319](https://arxiv.org/abs/2612.11319)).

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-B31B1B)](https://arxiv.org/abs/2612.11319)
[![Project Page](https://img.shields.io/badge/Project-Page-3267A8)](https://syh555.github.io/VidPhysOracle-project/)
[![Benchmark Repo](https://img.shields.io/badge/Benchmark-VidPhysOracle-24292F)](https://github.com/syh555/VidPhysOracle)
[![Datasets on Hugging Face](https://img.shields.io/badge/Datasets-Hugging%20Face-FFD21E)](https://huggingface.co/VidPhysOracle/datasets)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-Hugging%20Face-FFD21E)](https://huggingface.co/spaces/VidPhysOracle/leaderboard)

Evaluates generated videos against simulated reference rollouts across four material regimes—**rigid bodies**, **soft bodies**, **liquids**, and **gases (smoke)**—using 2D masks, renderer opacity passes, RGB frames, and reference metadata.

Documentation: [Shared Metric Reference](docs/metrics.md) · [Rigid](docs/rigid_metrics.md) · [Soft Body](docs/softbody_metrics.md) · [Liquid / Fluid](docs/fluid_metrics.md) · [Smoke (Gas)](docs/smoke_metrics.md)

## Overview

| Material | Evaluator | Core Observables (§4.2) | Composite Score (§4.3, 0–100) |
| --- | --- | --- | --- |
| [Rigid](docs/rigid_metrics.md) | `evaluate_rigidbench.py` | IoU, centroid L2, foreground Chamfer, surface-point ATE | $S_{\mathrm{rigid}}$ (Eq. 8; `--metrics mask ate`) |
| [Soft](docs/softbody_metrics.md) | `evaluate_softbody.py` | IoU, boundary Chamfer / HD95 / F1, centroid L2, frame-0 normalized height/width/area curves, presence & component consistency | $S_{\mathrm{soft}} = 100\,G^{0.50}D^{0.35}I^{0.15}$ (Eqs. 6, 9) |
| [Liquid](docs/fluid_metrics.md) | `evaluate_fluid.py` | IoU, Boundary IoU ($0.005H, 0.01H$), occupancy FSS ($0.02H, 0.10H$), matched-interval temporal $\Delta\mathrm{FSS}$ | $S_{\mathrm{liquid}} = 100\sqrt{S\,T}$ (Eqs. 7, 10; `--fluid_kind liquid`) |
| [Smoke](docs/smoke_metrics.md) | `evaluate_smoke.py` | Opacity level-set support ($\theta=0.25$; sensitivity $0.10, 0.50$), coarse occupancy & temporal $\Delta\mathrm{FSS}$ ($0.10H$), spread & onset | $S_{\mathrm{smoke}} = 100\sqrt{\frac{1}{2}(\bar J + \mathrm{FSS}_{0.10})\,\Delta\mathrm{FSS}_{0.10}}$ (Eq. 11; `--smoke_total`) |

Each composite maps agreement within its material category to $[0, 100]$ (higher is better; scales are material-specific). In the paper's human reference-fidelity study (§4.5, 247/640 consensus pairs), composites achieve a **78.75%** macro-average agreement (95% CI `[73.32%, 84.02%]`; per-material breakdown in [docs/metrics.md](docs/metrics.md#paper-validation-summary)).

All four evaluators also support the paper's §4.4 RGB baselines: **SSIM** and the **RGB temporal baseline** (negative MSE of consecutive signed RGB increments).

## Installation

Python 3.10+ is recommended (standalone or inside `VidPhysOracle`'s `vidphys-metric` environment):

```bash
conda create -n vidphys-metric python=3.10 -y
conda activate vidphys-metric
python -m pip install -r requirements.txt
```

To run the test suite and linter:

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
python -m pyflakes *.py tools/*.py tests/*.py
```

**Optional extractors** (only needed if extracting masks/tracks/depth on the fly; skip when passing precomputed inputs):
- **SAM 2**: install [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) and provide local `--sam2_checkpoint` and `--sam2_model_cfg` (e.g., `configs/sam2.1/sam2.1_hiera_l.yaml`).
- **CoTracker3**: install [`facebookresearch/co-tracker`](https://github.com/facebookresearch/co-tracker) and pass `--cotracker_checkpoint` for rigid `--metrics ate` without `--pred_tracks_dir`.
- **Video-Depth-Anything**: optional, only for rigid `--metrics depth`.

When invoked via [`VidPhysOracle/scripts/evaluate.py`](https://github.com/syh555/VidPhysOracle/blob/main/scripts/evaluate.py) (default `--metric-root worldModelMetric`), checkpoints default to `worldModelMetric/checkpoints/sam2.1_hiera_large.pt` and `worldModelMetric/checkpoints/scaled_offline.pth`. Direct CLIs accept any local file paths.

## Repository and input layout

```text
VidPhysOracle-Metrics/
├── evaluate_rigidbench.py          # Rigid-body evaluator (single sample)
├── evaluate_softbody.py            # Soft-body evaluator (single sample)
├── evaluate_fluid.py               # Liquid / binary-fluid evaluator (single sample)
├── evaluate_smoke.py               # Renderer-opacity smoke evaluator (single sample)
├── evaluate_*dataset.py            # Batch runners for rigid, soft, and fluid manifests
├── metrics_*.py                    # Metric primitives and material composite scores
├── io_utils.py                     # Reference/video/mask/opacity loaders
├── frame_align.py                  # Nominal-FPS temporal alignment
├── spatial_align.py                # Fixed prediction-to-GT spatial transform
├── sam2_tracker.py                 # Inline SAM 2 video mask tracking
├── mask_package.py                 # Versioned mask-package validator
├── prepare_fluid_masks.py          # Precompute reusable SAM 2 mask packages
├── tools/                          # Smoke controls and mask/ATE helpers
├── docs/                           # Per-material metric specifications
└── tests/                          # Unit, oracle, and integration tests
```

Canonical reference sample layout:

```text
sample/
├── metadata.json                   # fps, width, height, num_frames, objects
├── masks/obj_0001/000000.png       # Complete zero-padded binary PNG sequence
├── rgb/000000.png                  # Reference RGB frames (for RGB baselines)
└── depth/000000.npy                # GT depth for rigid ATE (.npy/.tif/.tiff)
```

```json
{
  "fps": 24,
  "width": 1920,
  "height": 1080,
  "num_frames": 48,
  "objects": [{"obj_id": 1, "name": "actor"}]
}
```

`io_utils.load_gt_sample` supports canonical `metadata.json`, Scene-DSL exports, and Blender pass exports (`render_assets/blender_manifest.json`). For raw VidPhysOracle gas exports, run `VidPhysOracle/scripts/prepare_gas_metadata.py` once to generate `metadata.json`. Precomputed prediction masks use `PRED_MASKS/obj_0001/000000.png` at the prediction video's native resolution and FPS.

## Quick Start

Use a fresh `--output_dir` for each run.

```bash
# Rigid body — mask metrics only
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --metrics mask --output_dir output/rigid_mask

# Rigid body — mask + surface-point ATE + rigid_total_score
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --pred_tracks_dir PRED_TRACKS --metrics mask ate --output_dir output/rigid_full

# Soft body — full observables + softbody_total_score
python evaluate_softbody.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --metric_mode fullmetric --output_dir output/soft_run

# Liquid — full observables + fluid_total_score
python evaluate_fluid.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --fluid_kind liquid --metric_mode fullmetric --output_dir output/fluid_run

# Smoke (renderer opacity) — observables + smoke_total_score
python evaluate_smoke.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --smoke_total --output_dir output/smoke_run
```

**Common options**:
- **Inline SAM 2**: replace `--generated_masks_dir` with `--sam2_checkpoint PATH --sam2_model_cfg CFG --sam2_prompt mask`.
- **Spatial policy**: `--spatial_policy strict` (default, tolerance `1e-3`), `letterbox`, or `center_crop`.
- **RGB baselines (§4.4)**: pass `--metrics perceptual --skip_lpips` (rigid) or `--appearance_metrics --skip_lpips` (soft, fluid, smoke) to compute SSIM and RGB temporal baseline without LPIPS weights.
- **Totals toggle**: rigid, soft, and liquid emit composite scores by default (`--no_legacy_totals` omits them); smoke enables its composite with `--smoke_total`.

### Batch Evaluation

Pass a JSON list of sample entries (`name`, `gt_sample_dir`, `pred_video`, and optional `generated_masks_dir` / `pred_sample_dir` / `pred_tracks_dir`):

```bash
python evaluate_dataset.py --manifest rigid.json --output_dir output/rigid_batch --metrics mask
python evaluate_softbody_dataset.py --manifest soft.json --output_dir output/soft_batch
python evaluate_fluid_dataset.py --manifest fluid.json --output_dir output/fluid_batch --fluid_kind liquid
```

For full multi-material benchmark runs (including transfer-conditioned references and scenario aggregation), use [`VidPhysOracle/scripts/evaluate.py`](https://github.com/syh555/VidPhysOracle/blob/main/scripts/evaluate.py).

## Citation

```bibtex
@article{su2026vidphysoracle,
  title   = {VidPhysOracle: Benchmarking Video World Models Against Physically Grounded Futures},
  author  = {Su, Yihan and Quan, Yuhao and Xiao, Xiaoyu and Zhang, Haoran and Yang, Xubo and Huang, Tao and Li, Wei},
  journal = {arXiv preprint arXiv:2612.11319},
  year    = {2026}
}
```

## License

[MIT License](LICENSE)
