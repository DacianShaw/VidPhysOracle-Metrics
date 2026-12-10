# Rigid-Body Metrics

Implementation: [metrics_rigid.py](../metrics_rigid.py), [metrics_mask.py](../metrics_mask.py), [metrics_point.py](../metrics_point.py), [evaluate_rigidbench.py](../evaluate_rigidbench.py) (`rigidbench_2d_v2`). See [metrics.md](metrics.md) for shared alignment and aggregation conventions.

## Observables (§4.2.1)

| Metric | Rollout Field (from frame 1) | Raw Field (from frame 0) | Definition |
| --- | --- | --- | --- |
| Mask IoU ($\uparrow$) | `iou_rollout_mean` | `iou` | $\|P_t \cap G_t\| / \|P_t \cup G_t\|$ |
| Centroid distance / $H$ ($\downarrow$) | `centroid_l2_h_rollout_mean` | `l2`, `dist` | $\|\mathbf{c}(P_t) - \mathbf{c}(G_t)\|_2 / H$ |
| Foreground Chamfer / $H$ ($\downarrow$) | `chamfer_h_rollout_mean` | `chamfer` | Sum of the two directed mean nearest-pixel distances over foreground pixels, divided by $H$ |
| Surface-point ATE / $H$ ($\downarrow$) | `ate_h_rollout_mean` | `ate` | Mean Euclidean error / $H$ pooled over jointly visible point–frame pairs |

Mask metrics average finite actors per frame, then frames. Both-empty masks give IoU `1.0` and `null` distances; one-empty masks give IoU `0.0` and `null` distances.

## Surface-Point Motion (ATE)

Up to `20` unique query points per actor (`--ate_points 20`) are sampled from the frame-0 GT mask (`seed=42`, `3` iterations of $3\times 3$ erosion, falling back to the uneroded mask if fewer than `k` pixels remain).

- **GT reference tracks**: paper §4.2.1 describes mesh barycentric projection as well as an alternative depth + object-poses construction. This codebase implements the **depth + camera intrinsics/extrinsics + per-frame `object_poses`** path (`metrics_point.gt_point_trajectory_with_depth`), loading GT depth from `.npy`, `.tif`, or `.tiff`. GT visibility checks positive camera depth, in-frame projection, actor mask membership, and depth occlusion (`point_depth <= rendered_depth * 1.01`).
- **Predicted tracks**: supply `--pred_tracks_dir` (`obj_0001.npy` of shape `(K, T, 2)`, optional `obj_0001_visibility.npy`) or extract with CoTracker3 (`--cotracker_checkpoint`). When `--pred_tracks_dir` is omitted, the evaluator reuses a cached `pred_tracks` directory only when every requested track and visibility file is present and matches its `provenance.json` (`format: rigid_pred_tracks_v1`, file SHA-256 hashes, prediction video hash, GT sample path, frame-0 mask hashes, `--ate_points`, object IDs, checkpoint path, and spatial transform); otherwise it runs CoTracker3. For explicit `--pred_tracks_dir` without a visibility file, finite points inside the valid mapped canvas (`spatial_valid_region.png`) are treated as visible.
- **Mask-only references**: exports without per-frame `object_poses` or GT depth support `--metrics mask` and `--metrics perceptual`.

## Composite Score (§4.3, Eq. 8)

Protocol `rigid_2d_total_v1` ($\phi(e; b) = 2^{-e/b}$):

$$S_{\mathrm{rigid}} = 25\Big[\bar J + c_m\,\phi(\bar D_{\mathrm{CD}}^{\mathrm{fg}}; 0.20) + c_m\,\phi(\bar D_{\mathrm{ctr}}; 0.10) + c_p\,\phi(\bar D_{\mathrm{ATE}}; 0.10)\Big]$$

- $c_m$ (`mask_pair_coverage_rollout`): jointly visible / union-visible actor–frame pairs.
- $c_p$ (`ate_visibility_coverage_rollout`): jointly visible / GT-visible point–frame pairs.
- Zero coverage zeroes its distance term; any other non-finite required input sets `rigid_total_score: null` (`rigid_total_score_valid: false`).
- Emitted by default when `--metrics mask ate` is selected (`--no_legacy_totals` omits it).
- Separate mask and ATE summaries for the same video can be combined per sample via `metrics_rigid.rigid_total_score(summary)` (converting JSON `null` to `NaN`).

## Usage

```bash
# Mask observables only
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --metrics mask --output_dir output/rigid_mask

# Full rigid score (mask + ATE)
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --generated_masks_dir PRED_MASKS \
  --pred_tracks_dir PRED_TRACKS --metrics mask ate --output_dir output/rigid_full

# ATE only (no prediction masks or SAM 2 required)
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --metrics ate \
  --cotracker_checkpoint CHECKPOINT --output_dir output/rigid_ate

# §4.4 RGB baselines (SSIM + RGB temporal baseline; no GT masks or LPIPS needed)
python evaluate_rigidbench.py \
  --gt_sample_dir GT --pred_video PRED.mp4 --metrics perceptual --skip_lpips \
  --output_dir output/rigid_rgb

# Batch evaluation
python evaluate_dataset.py --manifest rigid.json --metrics mask --output_dir output/rigid_batch
```

## Optional Diagnostics

- **Fixed-support point skill** (`ate_fixed_support_skill`, `ate_fixed_support_skill_rollout`, `point_fixed_support_exp_v1`): $\frac{1}{N}\sum_{i \in O} 2^{-e_i/0.10}$ over fixed GT-visible support $N$ (requires full reference coverage). Reported alongside ATE; excluded from $S_{\mathrm{rigid}}$.
- **LPIPS** (`--metrics perceptual` without `--skip_lpips`): adds AlexNet v0.1 LPIPS (requires cached weights).
- **Depth SI-MSE** (`--metrics depth`, [metrics_depth.py](../metrics_depth.py)): clip-level affine disparity alignment on GT depth in $(0, 100)$, reporting mean per-frame log-depth error variance via `--pred_depth_dir` or Video-Depth-Anything.
- **ATE fixture helper**: [tools/make_ideal_ate_inputs.py](../tools/make_ideal_ate_inputs.py) exports GT masks and depth/pose-projected tracks for pipeline testing.
