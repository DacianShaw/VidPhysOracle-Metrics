from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


FIXED_SUPPORT_POINT_SKILL_PROTOCOL = {
    "name": "point_fixed_support_exp_v1",
    "half_skill_height_ratio": 0.10,
    "denominator": "reference_visible_point_frames",
    "time_support": "complete_declared_reference",
    "aggregation": "sum_exp2_negative_error_over_half_point_divided_by_reference_count",
    "missing_contribution": 0.0,
    "no_reference_support": "not_applicable",
}


def fixed_support_point_skill(
    errors: np.ndarray,
    reference_visible_pairs: int,
    *,
    half_skill_error: float = 0.10,
) -> float:
    """Average per-observation exponential skill over fixed GT-visible support.

    ``errors`` contains normalized jointly visible errors (NaN for missing pairs).
    Missing observations contribute 0 against the fixed ``reference_visible_pairs``
    denominator.
    """
    if (
        isinstance(reference_visible_pairs, (bool, np.bool_))
        or not isinstance(reference_visible_pairs, (int, np.integer))
        or reference_visible_pairs < 0
    ):
        raise ValueError("reference_visible_pairs must be a nonnegative integer")
    if not np.isfinite(half_skill_error) or half_skill_error <= 0:
        raise ValueError("half_skill_error must be finite and positive")
    values = np.asarray(errors, dtype=np.float64)
    if np.any(np.isinf(values)) or np.any(values < 0):
        raise ValueError("Point errors must be nonnegative finite values or NaN")
    observed = values[~np.isnan(values)]
    if observed.size > reference_visible_pairs:
        raise ValueError("Observed errors exceed reference-visible support")
    if reference_visible_pairs == 0:
        return float("nan")
    return float(np.exp2(-observed / half_skill_error).sum() / reference_visible_pairs)


def sample_mask_points(
    mask: np.ndarray,
    k: int = 20,
    *,
    erosion_iterations: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Sample up to ``k`` unique points from an eroded first-frame mask."""
    if k <= 0:
        raise ValueError("k must be positive")
    if erosion_iterations < 0:
        raise ValueError("erosion_iterations must be non-negative")
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(
        mask.astype(np.uint8),
        kernel,
        iterations=erosion_iterations,
    ).astype(bool)
    ys, xs = np.where(eroded)
    if len(xs) < k:
        ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)

    points = np.column_stack([xs, ys]).astype(np.float32)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(points), min(k, len(points)), replace=False)
    return points[indices]


def point_in_bounds_pixel_coords(
    points_uv: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared pixel-center rounding and image-bounds check for GT and prediction points.

    Rounds continuous ``(..., 2)`` coordinates to nearest integer pixels
    (round-half-to-even) before testing ``0 <= x < width`` and ``0 <= y < height``.
    Returns ``(in_bounds, px, py)`` with safe clipped indices ``px, py`` for indexing.
    """
    pts = np.asarray(points_uv, dtype=np.float64)
    if pts.ndim < 1 or pts.shape[-1] != 2:
        raise ValueError(f"points_uv must have last dimension 2, got {pts.shape}")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    finite = np.isfinite(pts).all(axis=-1)
    safe_u = np.where(finite, pts[..., 0], 0.0)
    safe_v = np.where(finite, pts[..., 1], 0.0)
    rx = np.rint(safe_u).astype(np.int64)
    ry = np.rint(safe_v).astype(np.int64)
    in_bounds = finite & (rx >= 0) & (rx < width) & (ry >= 0) & (ry < height)
    px = np.clip(rx, 0, width - 1)
    py = np.clip(ry, 0, height - 1)
    return in_bounds, px, py


def unproject_points(points_uv: np.ndarray, depth: np.ndarray, intrinsics: Dict[str, float]) -> np.ndarray:
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    points_3d = []
    h, w = depth.shape[:2]
    for u, v in points_uv:
        x = int(round(float(u)))
        y = int(round(float(v)))
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        d = float(depth[y, x])
        if not np.isfinite(d) or d <= 0.0:
            points_3d.append([np.nan, np.nan, np.nan])
        else:
            points_3d.append([(u - cx) * d / fx, (v - cy) * d / fy, d])
    if not points_3d:
        return np.empty((0, 3), dtype=np.float64)
    return np.array(points_3d, dtype=np.float64)


def _rotation_translation(pose: Dict) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(pose["R"], dtype=np.float64), np.asarray(pose["t"], dtype=np.float64)


def _frame_value(value, frame_idx: int):
    if isinstance(value, list):
        return value[frame_idx]
    return value


def gt_point_trajectory_with_depth(
    query_points_uv: np.ndarray,
    frame0_depth: np.ndarray,
    metadata: Dict,
    obj_id: int,
    num_frames: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return projected tracks and positive camera-Z for visibility checks."""
    intr = metadata["camera_intrinsics"]
    cam_extr = metadata["camera_extrinsics"]
    poses = metadata["object_poses"][str(obj_id)]
    if len(poses) < num_frames:
        raise ValueError(
            f"Object {obj_id} has {len(poses)} poses, but {num_frames} are required"
        )
    camera_axis_sign = np.array([1.0, -1.0, 1.0], dtype=np.float64)

    p_cam0 = unproject_points(query_points_uv, frame0_depth, intr)
    p_cam0 = p_cam0 * camera_axis_sign

    r_cam0, t_cam0 = _rotation_translation(_frame_value(cam_extr, 0))
    p_world0 = (r_cam0 @ p_cam0.T).T + t_cam0

    r_obj0, t_obj0 = _rotation_translation(poses[0])
    p_local = (r_obj0.T @ (p_world0 - t_obj0).T).T

    tracks = []
    camera_depths = []
    for frame_idx in range(num_frames):
        r_obj, t_obj = _rotation_translation(poses[frame_idx])
        r_cam, t_cam = _rotation_translation(_frame_value(cam_extr, frame_idx))

        p_world = (r_obj @ p_local.T).T + t_obj
        p_cam_world_axes = (r_cam.T @ (p_world - t_cam).T).T
        p_cam = p_cam_world_axes * camera_axis_sign

        z = np.maximum(p_cam[:, 2], 1e-8)
        u = float(intr["fx"]) * p_cam[:, 0] / z + float(intr["cx"])
        v = float(intr["fy"]) * p_cam[:, 1] / z + float(intr["cy"])
        tracks.append(np.column_stack([u, v]))
        camera_depths.append(p_cam[:, 2])

    return (
        np.stack(tracks, axis=1).astype(np.float32),
        np.stack(camera_depths, axis=1).astype(np.float32),
    )


def gt_track_visibility(
    gt_tracks: np.ndarray,
    camera_depths: np.ndarray,
    gt_masks: Sequence[np.ndarray],
    gt_depths: Sequence[np.ndarray],
    *,
    depth_tolerance_ratio: float = 0.01,
) -> np.ndarray:
    """Official-style GT visibility from projection, mask, and rendered depth."""
    if depth_tolerance_ratio < 0:
        raise ValueError("depth_tolerance_ratio must be non-negative")
    tracks = np.asarray(gt_tracks)
    depths = np.asarray(camera_depths)
    if tracks.ndim != 3 or tracks.shape[2] != 2:
        raise ValueError(f"GT tracks must have shape KxTx2, got {tracks.shape}")
    if depths.shape != tracks.shape[:2]:
        raise ValueError(
            f"Camera-depth shape {depths.shape} differs from tracks {tracks.shape[:2]}"
        )
    if len(gt_masks) < tracks.shape[1] or len(gt_depths) < tracks.shape[1]:
        raise ValueError("GT mask/depth sequences are shorter than the point tracks")

    visibility = np.zeros(tracks.shape[:2], dtype=bool)
    for frame_idx in range(tracks.shape[1]):
        mask = np.asarray(gt_masks[frame_idx], dtype=bool)
        rendered_depth = np.asarray(gt_depths[frame_idx])
        if mask.shape != rendered_depth.shape:
            raise ValueError(
                f"GT mask/depth shapes differ at frame {frame_idx}: "
                f"{mask.shape} vs {rendered_depth.shape}"
            )
        height, width = mask.shape
        in_bounds, px, py = point_in_bounds_pixel_coords(
            tracks[:, frame_idx, :], width, height
        )
        for point_idx in range(tracks.shape[0]):
            point_depth = depths[point_idx, frame_idx]
            if not in_bounds[point_idx] or not np.isfinite(point_depth) or point_depth <= 0:
                continue
            x = int(px[point_idx])
            y = int(py[point_idx])
            if not mask[y, x]:
                continue
            pixel_depth = float(rendered_depth[y, x])
            if not np.isfinite(pixel_depth) or pixel_depth <= 0:
                continue
            if point_depth > pixel_depth * (1.0 + depth_tolerance_ratio):
                continue
            visibility[point_idx, frame_idx] = True
    return visibility


def normalized_track_errors(
    gt_tracks: np.ndarray,
    pred_tracks: np.ndarray,
    height: int,
    visibility: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a KxT array with normalized errors and NaN invalid pairs."""
    if height <= 0:
        raise ValueError("height must be positive")
    gt = np.asarray(gt_tracks)
    pred = np.asarray(pred_tracks)
    if gt.ndim != 3 or pred.ndim != 3 or gt.shape[2:] != (2,) or pred.shape[2:] != (2,):
        raise ValueError(f"Tracks must have shape KxTx2: gt={gt.shape}, pred={pred.shape}")
    if gt.shape[0] != pred.shape[0]:
        raise ValueError(f"Track point counts differ: gt={gt.shape}, pred={pred.shape}")
    frame_count = min(gt.shape[1], pred.shape[1])
    errors = np.linalg.norm(gt[:, :frame_count] - pred[:, :frame_count], axis=2) / height
    valid = np.isfinite(errors)
    if visibility is not None:
        visible = np.asarray(visibility, dtype=bool)
        if visible.ndim != 2 or visible.shape[0] != gt.shape[0] or visible.shape[1] < frame_count:
            raise ValueError(
                f"Visibility must cover KxT tracks: visibility={visible.shape}, "
                f"tracks={(gt.shape[0], frame_count)}"
            )
        valid &= visible[:, :frame_count]
    errors[~valid] = np.nan
    return errors


def ate_statistics(errors: np.ndarray) -> Dict[str, float]:
    """Summarize an error array while preserving its valid-pair count."""
    finite = np.asarray(errors, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "ate": float("nan"),
            "ate_std": float("nan"),
            "error_sum": 0.0,
            "valid_pairs": 0,
        }
    return {
        "ate": float(np.mean(finite)),
        "ate_std": float(np.std(finite)),
        "error_sum": float(np.sum(finite)),
        "valid_pairs": int(finite.size),
    }


def compute_ate(
    gt_tracks: np.ndarray,
    pred_tracks: np.ndarray,
    height: int,
    width: int,
    visibility: Optional[np.ndarray] = None,
) -> float:
    del width  # Kept in the public signature for backward compatibility.
    errors = normalized_track_errors(
        gt_tracks,
        pred_tracks,
        height,
        visibility=visibility,
    )
    return ate_statistics(errors)["ate"]


def load_pred_tracks(pred_tracks_dir: Path, obj_id: int) -> np.ndarray:
    path = pred_tracks_dir / f"obj_{int(obj_id):04d}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing predicted tracks: {path}")
    tracks = np.load(path).astype(np.float32)
    if tracks.ndim != 3 or tracks.shape[2] != 2:
        raise ValueError(f"Predicted tracks must have shape KxTx2: {path}")
    return tracks


def run_cotracker_on_frames(frame_paths: Sequence[Path], query_points_uv: np.ndarray, checkpoint: Optional[Path] = None):
    try:
        import torch
        from cotracker.predictor import CoTrackerPredictor
    except ImportError as exc:
        raise RuntimeError(
            "ATE requested without --pred_tracks_dir, but CoTracker3 is not installed. "
            "Install cotracker or provide precomputed obj_XXXX.npy tracks."
        ) from exc

    from io_utils import read_rgb

    frames = [read_rgb(path) for path in frame_paths]
    # CoTracker3 performs its own ``video / 255`` normalization internally.
    # Passing [0, 1] here would divide the input twice and collapse contrast.
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()[None]
    queries = np.column_stack([
        np.zeros(len(query_points_uv), dtype=np.float32),
        query_points_uv.astype(np.float32),
    ])
    queries = torch.from_numpy(queries)[None]

    if checkpoint is None:
        import inspect

        package_root = Path(inspect.getfile(CoTrackerPredictor)).resolve().parents[1]
        packaged_checkpoint = package_root / "checkpoints" / "scaled_offline.pth"
        checkpoint = packaged_checkpoint if packaged_checkpoint.is_file() else None

    model = (
        CoTrackerPredictor(checkpoint=str(checkpoint))
        if checkpoint is not None
        else CoTrackerPredictor()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    video = video.to(device)
    queries = queries.to(device)

    with torch.no_grad():
        pred_tracks, pred_visibility = model(video, queries=queries)

    tracks = pred_tracks[0].permute(1, 0, 2).cpu().numpy().astype(np.float32)
    visibility = pred_visibility[0].permute(1, 0).cpu().numpy().astype(bool)
    return tracks, visibility
