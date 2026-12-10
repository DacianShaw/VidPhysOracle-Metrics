# Smoke (Gas) Metrics

Implementation: [metrics_smoke.py](../metrics_smoke.py), [evaluate_smoke.py](../evaluate_smoke.py) (`smoke_opacity_levelset_v2`). Evaluates binary predicted smoke masks against renderer-exported continuous 2D opacity fields ([arXiv:2612.11319](https://arxiv.org/abs/2612.11319), §4.2.4 & §4.3).

## Opacity Level Sets, Occluders, and Diagnostics (§4.2.4)

- **Reference support**: uint8/uint16 opacity PNGs are normalized to $[0, 1]$, truncated below `--opacity_floor 0.002`, and thresholded at $G_t = \{x : \alpha_t(x) > \theta\}$ with principal $\theta = 0.25$ (`t025`) and sensitivity thresholds $\theta \in \{0.10, 0.50\}$ (`t010`, `t050`).
- **Occluder exclusion**: pixels where any declared occluder pass (`smoke_occluder_opacity_dirs`) exceeds `--occluder_threshold 0.5` are excluded on both sides. Temporal $\Delta\mathrm{FSS}$ compares support changes only on pixels observable at both interval endpoints ($V_t \cap V_{a(t)}$).
- **Spread & onset**: RMS spread is $r(M) = \sqrt{|M|^{-1}\sum_{x \in M} \|x - \mathbf{c}(M)\|_2^2} / H$. Expansion onset is the first rollout frame where spread strictly exceeds $1.1 \times$ that side's rollout-start spread (`--spread_onset_ratio 0.10`). Numeric principal fields (`SMOKE_PRINCIPAL_KEYS`) are copied to top-level JSON keys; boolean onset flags (`spread_onset_missing`, `spread_onset_extra`) appear under `objects[0]` and `per_object_smoke_metrics.csv`. Per-threshold keys (`*_t010`, `*_t025`, `*_t050`) are exported in full.
- **Additional diagnostics**: fine $0.02H$ FSS, boundary distances, plume top height (`top_h_curve_mae`), and reference Beer–Lambert optical depth ($-\ln(1 - \min(\alpha, 0.999))$).

## Composite Score (§4.3, Eq. 11)

Enable with `--smoke_total` (or `include_total_score=True`), computing `smoke_support_total_v2` at $\theta = 0.25$ and `rollout_start_frame = 1`:

$$S_{\mathrm{smoke}} = 100\sqrt{\tfrac{1}{2}\big(\bar J + \mathrm{FSS}_{0.10}\big)\,\Delta\mathrm{FSS}_{0.10}}$$

| Symbol | Field ($\theta = 0.25$) | Meaning |
| --- | --- | --- |
| $\bar J$ | `raw_iou_rollout_mean` | Exact visible-support overlap |
| $\mathrm{FSS}_{0.10}$ | `occupancy_fss_s10h_rollout_mean` | Neighborhood occupancy agreement ($0.10H$ odd window; `109` px at 1080p) |
| $\Delta\mathrm{FSS}_{0.10}$ | `temporal_change_fss_s10h_rollout_mean` | Matched-interval XOR change agreement over commonly observable pixels |

- **Eligibility**: requires `smoke_opacity_levelset_v2`, `principal_threshold == 0.25`, `rollout_start_frame == 1`, full reference duration coverage, visible GT support, at least one GT change on a commonly visible matched interval, and finite components in $[0, 1]$. Ineligible runs return `smoke_total_score: null` with an explicit `smoke_total_score_reason`.
- For downstream protocol-equality compatibility (`VidPhysOracle/scripts/evaluate.py`), `--smoke_total` remains opt-in and `smoke_total_score_protocol["status"]` retains its serialized value `"experimental"`.

## Metadata and Usage

Requires one declared smoke object in canonical `metadata.json`. For raw VidPhysOracle gas exports, run `VidPhysOracle/scripts/prepare_gas_metadata.py` first.

```json
{
  "fps": 24,
  "width": 1920,
  "height": 1080,
  "num_frames": 48,
  "objects": [{"obj_id": 1, "name": "smoke"}],
  "fluid_kind": "smoke",
  "rgb_dir": "frames/rgb",
  "render_video": "render.mp4",
  "smoke_opacity_dir": "frames/mask/1",
  "opacity_pass_metadata": "render_assets/pass_metadata.json",
  "smoke_occluder_opacity_dirs": ["frames/mask/2"]
}
```

```bash
# Precomputed prediction masks (or versioned mask package)
python evaluate_smoke.py \
  --gt_sample_dir GT_SAMPLE --pred_video PRED.mp4 \
  --generated_masks_dir PRED_MASKS --smoke_total \
  --output_dir output/smoke_run

# Inline SAM 2 tracking (prompts from GT frame-0 level set at 0.25)
python evaluate_smoke.py \
  --gt_sample_dir GT_SAMPLE --pred_video PRED.mp4 \
  --sam2_checkpoint /path/to/sam2.1_hiera_large.pt \
  --sam2_model_cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --smoke_total --output_dir output/smoke_sam2

# With §4.4 RGB baselines (SSIM + RGB temporal baseline, without LPIPS)
python evaluate_smoke.py \
  --gt_sample_dir GT_SAMPLE --pred_video PRED.mp4 \
  --generated_masks_dir PRED_MASKS --smoke_total \
  --appearance_metrics --skip_lpips --output_dir output/smoke_rgb
```

Outputs: `sample_smoke_metrics.json`, `per_object_smoke_metrics.csv`, `per_frame_smoke_metrics.csv`, `spatial_transform.json`, and (with `--appearance_metrics`) `per_frame_smoke_appearance.csv`.

### Controlled Perturbation Utility

[tools/smoke_controls.py](../tools/smoke_controls.py) runs controlled field and observer perturbations (`identity`, `freeze_start`, `delay3`, `shift_005h`, etc.) on a smoke opacity sequence:

```bash
python tools/smoke_controls.py \
  --gt_sample_dir GT_SAMPLE --output_dir output/smoke_controls \
  --controls identity freeze_start delay3 shift_005h --smoke_total
```
