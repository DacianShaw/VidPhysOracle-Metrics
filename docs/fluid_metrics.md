# Liquid / Fluid Metrics

Implementation: [metrics_fluid.py](../metrics_fluid.py), [evaluate_fluid.py](../evaluate_fluid.py) (`fluid_2d_mask_v5`). See [metrics.md](metrics.md) for shared alignment and empty-mask rules.

## Observables (§4.2.3)

Both `minimal` and `fullmetric` compute the core spatial and temporal mask observables ($H, W$ are reference dimensions):

| Metric | Output Fields | Definition |
| --- | --- | --- |
| Mask IoU ($\uparrow$) | `raw_iou_*` | $\|P_t \cap G_t\| / \|P_t \cup G_t\|$ |
| Boundary IoU ($\uparrow$) | `boundary_iou_d005h_*`, `boundary_iou_d010h_*` | Inner boundary-band IoU from $\max(1, \mathrm{round}(\tau H))$ $3\times 3$ erosions ($\tau \in \{0.005, 0.01\}$; `5` and `11` px at 1080p) |
| Occupancy FSS ($\uparrow$) | `occupancy_fss_s02h_*`, `occupancy_fss_s10h_*` | Fractions Skill Score at square width $\max(1, \mathrm{round}(sH))$ incremented by 1 if even ($s \in \{0.02, 0.10\}$; `23` and `109` px at 1080p) |
| Temporal change FSS ($\uparrow$) | `temporal_change_fss_s02h_*`, `temporal_change_fss_s10h_*` | FSS of $P_t \triangle P_{a(t)}$ vs. $G_t \triangle G_{a(t)}$ over matched distinct prediction intervals |
| Boundary distances / $H$ ($\downarrow$) | `boundary_chamfer_h_*`, `boundary_hd95_h_*` | Average directed contour distance and max directed 95th percentile / $H$ |

$$\mathrm{FSS}_s(P, G) = 1 - \frac{\sum_x [f_s(P, x) - f_s(G, x)]^2}{\sum_x [f_s(P, x)^2 + f_s(G, x)^2]}$$

- **Matched-observation intervals**: on the reference clock, frame $t$ is a new prediction observation when $j(t) = \mathrm{round}(t f_P / f_G)$ differs from $j(t - 1)$, with anchor $a(t)$ set to the previous new-observation frame (initially frame 0). Repeated prediction frames are skipped (`null`) rather than scored as frozen frames. Adjacent-reference-frame temporal FSS is retained as `temporal_change_fss_*_reference_clock_rollout_mean`.
- **`fullmetric` diagnostics**: adds centroid trajectory error (`centroid_trajectory_error_h_*`), projected area fraction ($\text{foreground} / (HW)$), presence rates (threshold $\max(4, \mathrm{round}(10^{-4}HW))$, conditioned on GT-present / GT-absent frames), and 8-connected components ($\ge \max(4, \mathrm{round}(10^{-3}A_{\max}))$).
- **Custom boundary bandwidths**: `metrics_fluid.boundary_iou(pred, gt, distance_px)` accepts any integer pixel width directly (e.g., `22` px for $1\%D$ and `44` px for $2\%D$ at 1080p as in paper Table 13).

## Composite Score (§4.3, Eqs. 7 & 10)

Protocol `fluid_mask_total_v1` computes $S_{\mathrm{liquid}} = 100\sqrt{S\,T}$ per object:

$$
\begin{aligned}
S &= \tfrac{1}{3}\Big[\bar J + \tfrac{1}{2}\big(\bar B_{0.005} + \bar B_{0.01}\big) + \tfrac{1}{2}\big(\mathrm{FSS}_{0.02} + \mathrm{FSS}_{0.10}\big)\Big], \\
T &= \tfrac{1}{2}\big(\Delta\mathrm{FSS}_{0.02} + \Delta\mathrm{FSS}_{0.10}\big).
\end{aligned}
$$

- **Eligibility**: requires `--fluid_kind liquid`, full GT duration coverage, at least one visible GT rollout frame (`np.any(mask)`), at least one GT support change over matched observation intervals (`valid_gt[t] ^ valid_gt[a(t)]`), and finite component scores in $[0, 1]$. Static, empty, or partial-coverage references (when overlap reaches `--rollout_start_frame`) return `null` with an explicit reason; a frozen or absent prediction against changing GT returns valid `0.0`.
- Sample `fluid_total_score` averages object totals only when every object is valid. Enabled by default for `--fluid_kind liquid` (`--no_legacy_totals` omits it). `--fluid_kind smoke` or `unspecified` outputs `null` with an explicit reason.

## Usage

Both `evaluate_fluid.py` and `evaluate_smoke.py` accept plain mask directories (`obj_0001/000000.png`) or versioned mask packages (`world_model_mask_package_v1`) created by `prepare_fluid_masks.py`. For Blender fluid pass exports, `io_utils.load_gt_sample` prefers dedicated binary masks in `frames/fluid_mask/` over renderer segmentation IDs in `frames/mask/`; `sample_fluid_metrics.json` records `gt_mask_layout`, `gt_mask_dir`, and `gt_mask_annotation_status`.

```bash
# Liquid evaluation + fluid_total_score
python evaluate_fluid.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --fluid_kind liquid --metric_mode fullmetric --output_dir output/fluid_run

# With §4.4 RGB baselines (SSIM + RGB temporal baseline, without LPIPS)
python evaluate_fluid.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --fluid_kind liquid --appearance_metrics --skip_lpips --output_dir output/fluid_rgb

# Precompute a reusable SAM 2 mask package
python prepare_fluid_masks.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --output_dir MASK_PACKAGE \
  --sam2_checkpoint SAM2.pt --sam2_model_cfg configs/sam2.1/sam2.1_hiera_l.yaml

# Batch evaluation
python evaluate_fluid_dataset.py \
  --manifest fluid.json --fluid_kind liquid --output_dir output/fluid_batch
```

For renderer-opacity smoke references, see the [smoke guide](smoke_metrics.md) (`evaluate_smoke.py`). For semi-automated visible-fluid reference mask generation from SAM 2 prompts, see [tools/generate_visible_fluid_masks_sam2.py](../tools/generate_visible_fluid_masks_sam2.py).
