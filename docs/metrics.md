# Shared Metric Reference

Shared alignment, geometry, aggregation, composite-score, and RGB-baseline specifications for **VidPhysOracle** ([arXiv:2612.11319](https://arxiv.org/abs/2612.11319), §4).

Material guides: [Rigid](rigid_metrics.md) · [Soft Body](softbody_metrics.md) · [Liquid / Fluid](fluid_metrics.md) · [Smoke (Gas)](smoke_metrics.md)

## Spatial and Temporal Alignment (§4.1)

All evaluators compare predictions against a reference rollout using a fixed spatial mapping and nominal-FPS alignment, without per-frame registration or temporal warping.

### Spatial Mapping (`spatial_transform_v2`)

One fixed affine map from prediction native pixels to GT pixels is applied consistently across RGB, masks, depth, 2D tracks, and inverse-mapped SAM 2 frame-0 prompts:

- `strict` (default): uniform scaling; requires relative aspect-ratio difference $\le 10^{-3}$.
- `letterbox` / `center_crop`: explicit uniform mappings when aspect ratios differ. Pixels outside `spatial_valid_region.png` are excluded from evaluation; distances still normalize by GT height $H$ and area fractions divide by $H \times W$.
- `stretch_legacy`: anisotropic resize retained for legacy compatibility.
- Resampling: `INTER_NEAREST_EXACT` (pixel-center) for masks and inverse SAM 2 prompts; `INTER_AREA` / `INTER_LINEAR` for RGB; analytic pixel-center affine transform for 2D tracks.

### Temporal Alignment

Evaluation runs on the reference clock through the shared physical endpoint (`evaluated_frame_count`):

- **Masks & visibility**: nearest frame on the reference clock, $j(t) = \mathrm{round}(t f_P / f_G)$.
- **2D tracks & rigid depth**: linear interpolation in physical time.
- **RGB**: linear interpolation for rigid; nearest frame for soft, liquid, and smoke.
- **Rollout window**: rollout summaries exclude frame 0 by default (`--rollout_start_frame 1`). Rigid raw compatibility fields (`iou`, `l2`/`dist`, `chamfer`, `ate`) and rigid `ssim` include frame 0.

## Geometry, Empty Masks, and Aggregation (§4.1–§4.2)

Distances with the `_h` suffix are pixels divided by GT height $H$. Contours are `mask & ~erode(mask)` using a $3\times 3$ square kernel with zero exterior padding.

- **Rigid foreground Chamfer**: sum of the two directed mean nearest-pixel distances over all foreground pixels, divided by $H$.
- **Soft / fluid boundary Chamfer**: average of the two directed mean contour distances, divided by $H$.
- **Boundary HD95**: max of the two directed 95th-percentile contour distances, divided by $H$.
- **Boundary F1**: contour precision/recall F1 with OpenCV elliptical dilation radius $\max(1, \mathrm{round}(0.01H))$.
- **Boundary IoU**: IoU of inner bands from $\max(1, \mathrm{round}(\tau H))$ square erosions ($\tau \in \{0.005, 0.01\}$).
- **FSS**: square box filter of width $w = \max(1, \mathrm{round}(sH))$, incremented by 1 if even ($s \in \{0.02, 0.10\}$; `23` and `109` px at 1080p), with zero exterior occupancy and fixed window area.

| Case | Rigid | Soft / Liquid / Smoke |
| --- | --- | --- |
| Both masks empty | IoU = `1.0`; centroid / Chamfer = `null` | IoU, contour / centroid, Boundary F1 / IoU, occupancy FSS = `null` |
| One mask empty | IoU = `0.0`; centroid / Chamfer = `null` | Overlap / F1 / FSS = `0.0`; distance penalty = $\sqrt{H^2+W^2}/H$ |
| Neither support changes | — | Temporal $\Delta\mathrm{FSS}$ = `null` |
| One side changes | — | Temporal $\Delta\mathrm{FSS}$ = `0.0` |

**Aggregation**:
- **Rigid masks**: average finite actors per frame, then average finite frames.
- **Rigid ATE**: pool jointly visible point–frame pairs across actors and frames.
- **Soft / Liquid / Smoke**: average finite rollout frames (or matched intervals) per actor, then average finite actors.
- **RGB baselines**: average across evaluated frames.
- **JSON values**: `0.0` is a valid observed value (zero overlap/skill for higher-is-better metrics; zero error for distance, ATE, and RGB temporal baseline metrics); `null` (`NaN`) denotes undefined/not applicable and is excluded from finite means.

## Unified Physical Consistency Scores (§4.3)

With $\phi(e; b) = 2^{-e/b}$ and $\psi(e; b) = e^{-e/b}$, each composite maps material agreement to $[0, 100]$:

- **Rigid** (`rigid_2d_total_v1`, `--metrics mask ate`):
  $$S_{\mathrm{rigid}} = 25\Big[\bar J + c_m\,\phi(\bar D_{\mathrm{CD}}^{\mathrm{fg}};0.20) + c_m\,\phi(\bar D_{\mathrm{ctr}};0.10) + c_p\,\phi(\bar D_{\mathrm{ATE}};0.10)\Big]$$
- **Soft** (`softbody_mask_total_v2`, `fullmetric`):
  $$S_{\mathrm{soft}} = 100\, G^{0.50} D^{0.35} I^{0.15}$$
- **Liquid** (`fluid_mask_total_v1`, `--fluid_kind liquid`):
  $$S_{\mathrm{liquid}} = 100\sqrt{S\,T}$$
- **Smoke** (`smoke_support_total_v2`, `--smoke_total` at $\theta=0.25$):
  $$S_{\mathrm{smoke}} = 100\sqrt{\tfrac{1}{2}(\bar J + \mathrm{FSS}_{0.10})\,\Delta\mathrm{FSS}_{0.10}}$$

Rigid, soft, and liquid composites are enabled by default (`--no_legacy_totals` omits them). Smoke composite is enabled with `--smoke_total`. Missing required terms invalidate the score (`null`) without reweighting.

## Appearance and Temporal Baselines (§4.4)

- **SSIM**: $11\times 11$ Gaussian window ($\sigma = 1.5$), $C_1 = 0.01^2$, $C_2 = 0.03^2$ on RGB in $[0, 1]$ (negative values retained).
- **RGB temporal baseline**: negative MSE between reference and predicted consecutive signed RGB increments in $[0, 1]$, excluding spatial-transform padding from both numerator and denominator:
  $$-\frac{1}{3|V||T|}\sum_{t\in T}\sum_{x\in V}\sum_{c=1}^{3}\big[(P_t - P_{t-1})_{x,c} - (G_t - G_{t-1})_{x,c}\big]^2$$
  Evaluated over frames `1..N-1` for rigid (`--metrics perceptual`) and `max(1, rollout_start_frame)..N-1` against `t - 1` for soft, liquid, and smoke (`--appearance_metrics`). Single-frame sequences return `null` with `0` transitions.
- **Optional diagnostics**: omitting `--skip_lpips` additionally computes AlexNet v0.1 LPIPS (requires cached weights in `TORCH_HOME` and minimum $32\times 32$ region; `--skip_lpips` lowers the minimum to $11\times 11$ with no weights needed). On soft, liquid, and smoke evaluators, `--appearance_roi x0 y0 x1 y1` adds ROI scores alongside full-frame scores and `--appearance_device` selects the SSIM/LPIPS device. Rigid `--metrics depth` computes clip-level disparity-aligned SI-MSE ([metrics_depth.py](../metrics_depth.py)).

## Paper Validation Summary

- **Human judgment (§4.5, Tables 5–7)**: 10 annotators, 640 pairwise comparisons (3,200 ratings); 247/640 (38.59%) reached $\ge 4/5$ consensus. Composite consensus agreement: Rigid `75.00%` (57/76, $\alpha=0.441$), Soft `82.81%` (53/64, $\alpha=0.424$; IoU/centroid `84.38%`), Liquid `79.59%` (39/49, $\alpha=0.490$), Gas `t025` `77.59%` (45/58, $\alpha=0.331$); macro-average `78.75%` (`[73.32%, 84.02%]`).
- **Controlled perturbations (§4.6, Table 8)**: on two 1080p/24 fps liquid sequences (draining tank / U-connector), identity scores `100.0 / 100.0`, $0.05H$ shift `45.9 / 39.9`, 1-frame delay `81.9 / 86.1`, 4-frame delay `73.3 / 73.9`, and frame-0 freeze `0.0 / 0.0`.
- **Resolution & bandwidth ablations (§5.5, Tables 12–13)**: downsampling 1080p $\to$ 288p shifts GT-resampling IoU by `-3.27` / `-4.07` / `-1.44` pp (SAM 2.1 Large: `-3.70` / `-3.71` / `-2.67` pp), liquid projected-area MAE $< 2.0\times 10^{-4}$, and occupancy FSS $> 0.9998$.
