# Soft-Body Metrics

Implementation: [metrics_softbody.py](../metrics_softbody.py), [evaluate_softbody.py](../evaluate_softbody.py) (`softbody_2d_mask_v3`). See [metrics.md](metrics.md) for shared alignment and empty-mask rules.

## Observables (§4.2.2)

| Metric | Rollout Field | Mode | Definition |
| --- | --- | --- | --- |
| Mask IoU ($\uparrow$) | `raw_iou_rollout_mean` | `minimal`, `fullmetric` | $\|P_t \cap G_t\| / \|P_t \cup G_t\|$ |
| Boundary Chamfer / $H$ ($\downarrow$) | `boundary_chamfer_h_rollout_mean` | `minimal`, `fullmetric` | Average of the two directed mean contour distances / $H$ |
| Boundary HD95 / $H$ ($\downarrow$) | `boundary_hd95_h_rollout_mean` | `minimal`, `fullmetric` | Max of the two directed 95th-percentile contour distances / $H$ |
| Boundary F1 ($\uparrow$) | `boundary_f1_h010_rollout_mean` | `fullmetric` | Contour F1 with elliptical dilation radius $\max(1, \mathrm{round}(0.01H))$ |
| Centroid distance / $H$ ($\downarrow$) | `centroid_distance_h_rollout_mean` | `fullmetric` | Projected centroid L2 distance / $H$ |
| Response curves ($\downarrow$) | `height_curve_mae`, `width_curve_mae`, `area_curve_mae` | `fullmetric` | MAE of bounding-box height, width, and mask area normalized by each side's frame 0 |
| Presence mismatch ($\downarrow$) | `object_missing_rate`, `false_positive_rate` | `fullmetric` | Missing (`gt & ~pred`) and spurious (`pred & ~gt`) rates over all rollout frames |
| Component mismatch ($\downarrow$) | `topology_violation_frame_rate` | `fullmetric` | Fraction of jointly visible rollout frames whose 8-connected component count ($\ge \max(4, \mathrm{round}(10^{-3}A_0))$) differs from GT |
| Component count MAE ($\downarrow$) | `component_count_mae` | `fullmetric` | Mean absolute difference in 8-connected component count across all rollout frames |

Metrics average finite rollout frames per actor, then finite actors.

## Response Curves and Events

Bounding-box height, width, and mask area divide each frame by that sequence's own frame-0 value (undefined if frame 0 is empty). `derived_event_metrics` records the first extremum of each normalized curve—minimum height (`max_compression`), maximum width (`max_width`), maximum area (`max_area`)—using `--event_amplitude_threshold` (default `0.02`) to determine event presence. Optional `--gt_events_json` / `--pred_events_json` (or `softbody_events` in GT metadata) additionally run `match_annotated_events`.

## Composite Score (§4.3, Eqs. 6 & 9)

Protocol `softbody_mask_total_v2` (computed in `fullmetric` mode; $\psi(e; b) = e^{-e/b}$):

$$
\begin{aligned}
G &= \tfrac{1}{2}\big(\bar J + \bar F^{\partial}\big), \qquad
D = \sqrt{\psi(\bar D_{\mathrm{ctr}}; 0.10)\,\psi(E; 0.25)}, \\
I &= \sqrt{\big[1 - \mathrm{clip}_{[0,1]}(r_{\mathrm{miss}} + r_{\mathrm{fp}})\big](1 - r_{\mathrm{comp}})}, \\
S_{\mathrm{soft}} &= 100\, G^{0.50} D^{0.35} I^{0.15},
\end{aligned}
$$

where $E$ is the mean of `height_curve_mae`, `width_curve_mae`, and `area_curve_mae`.

- Complete presence mismatch ($r_{\mathrm{miss}} + r_{\mathrm{fp}} \ge 1$) sets $I = 0$ even without jointly visible frames; an empty frame-0 mask makes $E$ undefined (`null`) and invalidates the total.
- Sample `softbody_total_score` averages per-object totals only when every declared object is valid.
- Enabled by default in `fullmetric` (`--no_legacy_totals` or `include_legacy_totals=False` omits it; `minimal` omits it).
- **Paper Table 14 (LoRA evaluation)** reports `softbody_total_score` (0–100), `softbody_geometry_score`, `softbody_trajectory_score`, `softbody_deformation_score`, `softbody_dynamics_score`, `softbody_integrity_score`, `raw_iou_rollout_mean`, `boundary_chamfer_h_rollout_mean`, `boundary_hd95_h_rollout_mean`, `centroid_distance_h_rollout_mean`, and `object_missing_rate`.

## Usage

```bash
# Full observables + softbody_total_score
python evaluate_softbody.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --metric_mode fullmetric --output_dir output/soft_run

# Annotated prediction sample
python evaluate_softbody.py \
  --gt_sample_dir GT --pred_sample_dir PRED_SAMPLE \
  --metric_mode fullmetric --output_dir output/soft_sample_run

# With §4.4 RGB baselines (SSIM + RGB temporal baseline, without LPIPS)
python evaluate_softbody.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --metric_mode fullmetric --appearance_metrics --skip_lpips --output_dir output/soft_rgb

# Batch evaluation
python evaluate_softbody_dataset.py --manifest soft.json --output_dir output/soft_batch
```

Outputs: `sample_softbody_metrics.json`, `per_frame_softbody_metrics.csv`, `per_object_softbody_metrics.csv`, `spatial_transform.json`, and (with `--appearance_metrics`) `per_frame_softbody_appearance.csv`.
