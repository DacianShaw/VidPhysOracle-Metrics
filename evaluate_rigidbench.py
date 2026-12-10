import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from frame_align import (
    align_numeric_sequence_linear,
    align_rgb_frames_linear,
    align_sequence_nearest,
    align_tracks_linear,
    align_visibility_nearest,
    evaluated_frame_count,
    iter_interpolated_rgb_frames_linear,
)
from io_utils import (
    object_id,
    require_complete_mask_sequence,
    ensure_dir,
    extract_video_frames,
    file_sha256,
    frame_name,
    load_depth_sequence,
    load_gt_depth,
    load_gt_masks,
    load_gt_rgb_paths,
    load_gt_sample,
    load_json,
    load_masks,
    object_mask_dir,
    read_rgb,
    save_json,
    write_csv,
    write_mask,
)
from metrics_depth import (
    RIGIDBENCH_MAX_VALID_DEPTH,
    estimate_depth_for_frames,
    rigidbench_si_mse_sequence,
)
from metrics_mask import mask_bbox, mask_centroid, nanmean
from metrics_perceptual import (
    compute_perceptual_metrics,
    rgb_temporal_baseline,
    rgb_temporal_baseline_stream,
)
from metrics_point import (
    FIXED_SUPPORT_POINT_SKILL_PROTOCOL,
    ate_statistics,
    fixed_support_point_skill,
    gt_point_trajectory_with_depth,
    gt_track_visibility,
    load_pred_tracks,
    normalized_track_errors,
    point_in_bounds_pixel_coords,
    run_cotracker_on_frames,
    sample_mask_points,
)
from metrics_rigid import (
    RIGID_EVALUATION_PROTOCOL,
    RIGID_TOTAL_SCORE_PROTOCOL,
    compute_rigid_mask_metrics,
    rigid_total_score,
)
from sam2_tracker import track_with_sam2
from metric_options import add_legacy_totals_argument
from spatial_align import (
    SPATIAL_PREPROCESSING_PROTOCOL,
    SpatialTransform,
    add_spatial_transform_args,
    build_spatial_transform,
    transform_rgb_frames,
    write_spatial_transform_artifacts,
)


def _object_name(obj: Dict[str, Any]) -> str:
    raw = obj.get("name")
    if raw is not None and str(raw).strip():
        return str(raw)
    return f"obj_{object_id(obj):04d}"


def _load_generated_masks_from_dir(
    mask_dir: Path,
    obj_ids: List[int],
    num_frames: int,
    height: int,
    width: int,
) -> Dict[int, List[np.ndarray]]:
    return {
        obj_id: load_masks(mask_dir, obj_id, num_frames, height, width, require_complete=True)
        for obj_id in obj_ids
    }


def _save_aligned_masks(
    masks_by_obj: Dict[int, List[np.ndarray]],
    output_dir: Path,
    src_fps: float,
    dst_fps: float,
    dst_count: int,
    spatial_transform: SpatialTransform,
) -> Dict[int, List[np.ndarray]]:
    aligned = {}
    for obj_id, masks in masks_by_obj.items():
        obj_dir = object_mask_dir(output_dir, obj_id)
        ensure_dir(obj_dir)
        aligned_masks = align_sequence_nearest(masks, src_fps, dst_fps, dst_count)
        aligned_masks = [
            spatial_transform.apply_mask(
                mask,
                name=f"prediction mask obj_id={obj_id} frame={idx}",
            )
            for idx, mask in enumerate(aligned_masks)
        ]
        for idx, mask in enumerate(aligned_masks):
            write_mask(obj_dir / frame_name(idx), mask)
        aligned[obj_id] = aligned_masks
    return aligned


def _mean_metric(rows: List[Dict[str, Any]], key: str) -> float:
    return nanmean([row[key] for row in rows if key in row])


def _require_time_coverage(
    src_count: int,
    src_fps: float,
    dst_count: int,
    dst_fps: float,
    label: str,
) -> None:
    if src_count <= 0 or src_fps <= 0 or dst_count <= 0 or dst_fps <= 0:
        raise ValueError(f"{label} has invalid frame count or FPS")
    src_last_time = (src_count - 1) / src_fps
    dst_last_time = (dst_count - 1) / dst_fps
    if src_last_time + 1e-9 < dst_last_time:
        raise ValueError(
            f"{label} ends at {src_last_time:.6f}s but evaluation requires "
            f"coverage through {dst_last_time:.6f}s"
        )


def _compute_mask_rows(
    gt_masks_by_obj: Dict[int, List[np.ndarray]],
    gen_masks_by_obj: Dict[int, List[np.ndarray]],
    obj_names: Dict[int, str],
    evaluated_frames: int,
    fps: float,
    height: int,
    width: int,
    valid_region: np.ndarray,
) -> List[Dict[str, Any]]:
    rows = []
    for frame_idx in range(evaluated_frames):
        for obj_id, gt_masks in gt_masks_by_obj.items():
            gt_mask = gt_masks[frame_idx] & valid_region
            gen_mask = gen_masks_by_obj[obj_id][frame_idx] & valid_region
            metrics = compute_rigid_mask_metrics(gen_mask, gt_mask, height, width)
            center = mask_centroid(gen_mask)
            gt_center = mask_centroid(gt_mask)
            bbox = mask_bbox(gen_mask)
            row = {
                "frame_idx": frame_idx,
                "time_sec": frame_idx / fps,
                "obj_id": obj_id,
                "object_name": obj_names.get(obj_id, f"obj_{obj_id:04d}"),
                "pred_visible": center is not None,
                "gt_visible": gt_center is not None,
                "iou": metrics["iou"],
                "l2": metrics["dist"],
                "dist": metrics["dist"],
                "chamfer": metrics["chamfer"],
                "center_x": None if center is None else float(center[0]),
                "center_y": None if center is None else float(center[1]),
                "x1": None if bbox is None else bbox[0],
                "y1": None if bbox is None else bbox[1],
                "x2": None if bbox is None else bbox[2],
                "y2": None if bbox is None else bbox[3],
                "area": int(gen_mask.sum()),
            }
            rows.append(row)
    return rows


def _frame_actor_mean(
    rows: List[Dict[str, Any]],
    key: str,
    start_frame: int = 0,
) -> float:
    """Average finite actors within each frame, then average finite frames."""
    grouped: Dict[int, List[float]] = {}
    for row in rows:
        frame_idx = int(row["frame_idx"])
        if frame_idx < start_frame or key not in row:
            continue
        grouped.setdefault(frame_idx, []).append(row[key])
    return nanmean([nanmean(values) for _, values in sorted(grouped.items())])


def _mask_pair_coverage(
    rows: List[Dict[str, Any]],
    start_frame: int = 0,
) -> float:
    """Fraction of union-visible actor frames where both masks are visible."""
    union_visible = 0
    jointly_visible = 0
    for row in rows:
        if int(row["frame_idx"]) < start_frame:
            continue
        gt_visible = bool(row.get("gt_visible", False))
        pred_visible = bool(row.get("pred_visible", False))
        if gt_visible or pred_visible:
            union_visible += 1
            jointly_visible += int(gt_visible and pred_visible)
    if union_visible == 0:
        return float("nan")
    return jointly_visible / union_visible


def _compute_object_rows(
    per_frame_rows: List[Dict[str, Any]],
    rollout_start_frame: int,
    *,
    include_mask_metrics: bool = True,
) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for row in per_frame_rows:
        if "obj_id" not in row:
            continue
        grouped.setdefault(int(row["obj_id"]), []).append(row)

    object_rows = []
    for obj_id, rows in sorted(grouped.items()):
        rollout_rows = [
            row for row in rows if int(row["frame_idx"]) >= rollout_start_frame
        ]
        object_row = {
            "obj_id": obj_id,
            "object_name": rows[0].get("object_name", f"obj_{obj_id:04d}"),
            "frames": len(rows),
            "rollout_frames": len(rollout_rows),
            "ate": _mean_metric(rows, "ate"),
        }
        if include_mask_metrics:
            object_row.update({
                "iou": _mean_metric(rows, "iou"),
                "l2": _mean_metric(rows, "l2"),
                "dist": _mean_metric(rows, "dist"),
                "chamfer": _mean_metric(rows, "chamfer"),
                "iou_rollout_mean": _mean_metric(rollout_rows, "iou"),
                "centroid_l2_h_rollout_mean": _mean_metric(rollout_rows, "l2"),
                "chamfer_h_rollout_mean": _mean_metric(rollout_rows, "chamfer"),
                "mask_pair_coverage": _mask_pair_coverage(rows),
                "mask_pair_coverage_rollout": _mask_pair_coverage(
                    rows,
                    rollout_start_frame,
                ),
            })
        object_rows.append(object_row)
    return object_rows


def _add_depth_metrics(
    per_frame_rows: List[Dict[str, Any]],
    sample,
    args,
    aligned_frame_paths: List[Path],
    evaluated_frames: int,
    pred_fps: float,
    spatial_transform: SpatialTransform,
) -> Dict[str, Any]:
    max_valid_depth = args.depth_max_valid if args.depth_max_valid > 0 else None
    pred_depth_space = getattr(args, "pred_depth_space", "source_video")
    gt_depths = load_gt_depth(sample, evaluated_frames)
    if args.pred_depth_dir:
        pred_depths = load_depth_sequence(Path(args.pred_depth_dir))
        override_depth_fps = getattr(args, "pred_depth_fps", None)
        pred_depth_fps = pred_fps if override_depth_fps is None else float(override_depth_fps)
        if not np.isfinite(pred_depth_fps) or pred_depth_fps <= 0:
            raise ValueError("--pred_depth_fps must be finite and positive")
        _require_time_coverage(
            len(pred_depths),
            pred_depth_fps,
            evaluated_frames,
            sample.fps,
            "Prediction depth sequence",
        )
        if pred_depth_space == "source_video":
            pred_depths = [
                spatial_transform.apply_depth(
                    depth,
                    name=f"prediction depth frame {frame_idx}",
                )
                for frame_idx, depth in enumerate(pred_depths)
            ]
        else:
            for frame_idx, depth in enumerate(pred_depths):
                spatial_transform.validate_target_shape(
                    depth,
                    f"GT-aligned prediction depth frame {frame_idx}",
                )
        pred_depths = align_numeric_sequence_linear(
            pred_depths,
            pred_depth_fps,
            sample.fps,
            evaluated_frames,
        )
    else:
        pred_depth_fps = sample.fps
        pred_depths = estimate_depth_for_frames(
            aligned_frame_paths,
            Path(args.output_dir) / "generated_depth",
            video_depth_anything_dir=Path(args.video_depth_anything_dir) if args.video_depth_anything_dir else None,
            checkpoint=Path(args.vda_checkpoint) if args.vda_checkpoint else None,
            encoder=args.vda_encoder,
            metric=args.vda_metric,
            input_size=args.vda_input_size,
            max_res=args.vda_max_res,
            fp32=args.vda_fp32,
        )

    valid_region = spatial_transform.valid_target_mask()
    pred_depths = [
        np.where(valid_region, depth, np.nan).astype(np.float32)
        for depth in pred_depths
    ]

    score, frame_scores, disparity_scale, disparity_shift = (
        rigidbench_si_mse_sequence(
            pred_depths,
            gt_depths,
            max_valid_depth=max_valid_depth,
        )
    )
    for row in per_frame_rows:
        row["si_mse"] = frame_scores[row["frame_idx"]]
    return {
        "si_mse": score,
        "depth_disparity_affine_scale": disparity_scale,
        "depth_disparity_affine_shift": disparity_shift,
        "depth_max_valid": max_valid_depth,
        "pred_depth_fps": pred_depth_fps,
        "pred_depth_space": (
            pred_depth_space if args.pred_depth_dir else "gt_aligned_auto"
        ),
    }


def _add_perceptual_metrics(
    per_frame_rows: List[Dict[str, Any]],
    sample,
    aligned_frame_paths: List[Path],
    evaluated_frames: int,
    compute_lpips: bool,
    valid_region: np.ndarray,
    tracking_frame_paths: Optional[List[Path]] = None,
    pred_fps: Optional[float] = None,
) -> Dict[str, Any]:
    gt_paths = load_gt_rgb_paths(sample, evaluated_frames)
    frame_metrics = []
    for pred_path, gt_path in zip(aligned_frame_paths, gt_paths):
        frame_metrics.append(
            compute_perceptual_metrics(
                pred_path,
                gt_path,
                compute_lpips=compute_lpips,
                valid_mask=valid_region,
            )
        )
    if tracking_frame_paths is not None and pred_fps is not None:
        pred_rgbs = iter_interpolated_rgb_frames_linear(
            tracking_frame_paths,
            pred_fps,
            sample.fps,
            evaluated_frames,
        )
        gt_rgbs = (read_rgb(gt_path) for gt_path in gt_paths)
        temporal_frame_scores, temporal_mean, temporal_transitions = (
            rgb_temporal_baseline_stream(
                pred_rgbs,
                gt_rgbs,
                valid_mask=valid_region,
                start_frame=1,
            )
        )
    else:
        temporal_frame_scores, temporal_mean, temporal_transitions = rgb_temporal_baseline(
            aligned_frame_paths,
            gt_paths,
            valid_mask=valid_region,
            start_frame=1,
        )

    for row in per_frame_rows:
        frame_idx = int(row["frame_idx"])
        metrics = frame_metrics[frame_idx]
        row["ssim"] = metrics["ssim"]
        row["lpips"] = metrics["lpips"]
        row["rgb_temporal_baseline"] = temporal_frame_scores[frame_idx]

    return {
        "ssim": nanmean([m["ssim"] for m in frame_metrics]),
        "lpips": nanmean([m["lpips"] for m in frame_metrics]),
        "rgb_temporal_baseline": temporal_mean,
        "rgb_temporal_baseline_transitions": temporal_transitions,
    }


def _pred_track_path(pred_tracks_dir: Path, obj_id: int) -> Path:
    return pred_tracks_dir / f"obj_{int(obj_id):04d}.npy"


def _pred_visibility_path(pred_tracks_dir: Path, obj_id: int) -> Path:
    return pred_tracks_dir / f"obj_{int(obj_id):04d}_visibility.npy"


def _has_pred_tracks(pred_tracks_dir: Path, obj_ids: List[int]) -> bool:
    return pred_tracks_dir.is_dir() and all(
        _pred_track_path(pred_tracks_dir, obj_id).is_file() for obj_id in obj_ids
    )


PRED_TRACKS_PROVENANCE_FORMAT = "rigid_pred_tracks_v1"
PRED_TRACKS_PROVENANCE_FILE = "provenance.json"


def _strict_json_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _save_npy_atomic_with_sha256(path: Path, array: np.ndarray) -> str:
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array)
        digest = file_sha256(tmp_path)
        os.replace(tmp_path, path)
        return digest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _save_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _auto_pred_tracks_candidates(args) -> List[Path]:
    pred_video = Path(args.pred_video).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    return [
        output_dir / "pred_tracks",
        pred_video.parent / f"{pred_video.stem}_pred_tracks",
        pred_video.parent / "pred_tracks" / pred_video.stem,
        pred_video.parent / "pred_tracks",
    ]


def _build_pred_tracks_provenance(
    pred_video: Path,
    sample,
    ate_points: int,
    spatial_transform: SpatialTransform,
    obj_ids: List[int],
    gt_masks_by_obj: Dict[int, List[np.ndarray]],
    cotracker_checkpoint: Optional[str],
) -> Dict[str, Any]:
    return {
        "format": PRED_TRACKS_PROVENANCE_FORMAT,
        "pred_video_sha256": file_sha256(pred_video),
        "gt_sample_dir": str(sample.sample_dir),
        "ate_points": int(ate_points),
        "obj_ids": [int(obj_id) for obj_id in obj_ids],
        "frame0_masks_sha256": {
            str(int(obj_id)): hashlib.sha256(
                np.ascontiguousarray(gt_masks_by_obj[obj_id][0], dtype=bool).tobytes()
            ).hexdigest()
            for obj_id in obj_ids
        },
        "cotracker_checkpoint": (
            str(Path(cotracker_checkpoint).expanduser().resolve())
            if cotracker_checkpoint
            else None
        ),
        "spatial_transform": spatial_transform.to_dict(),
    }


def _load_verified_pred_tracks_cache(
    pred_tracks_dir: Path,
    expected: Dict[str, Any],
) -> Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Read, hash-verify, and deserialize cached tracks in one pass (no TOCTOU)."""
    provenance_path = pred_tracks_dir / PRED_TRACKS_PROVENANCE_FILE
    if not provenance_path.is_file():
        return None
    try:
        recorded = load_json(provenance_path)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(recorded, dict):
        return None
    required_keys = set(expected.keys()) | {"track_files_sha256"}
    if set(recorded.keys()) != required_keys:
        return None
    if not all(_strict_json_equal(recorded[key], value) for key, value in expected.items()):
        return None
    recorded_hashes = recorded["track_files_sha256"]
    if not isinstance(recorded_hashes, dict):
        return None
    expected_filenames = set()
    for obj_id in expected["obj_ids"]:
        expected_filenames.add(_pred_track_path(pred_tracks_dir, obj_id).name)
        expected_filenames.add(_pred_visibility_path(pred_tracks_dir, obj_id).name)
    if set(recorded_hashes.keys()) != expected_filenames:
        return None

    verified_arrays: Dict[str, np.ndarray] = {}
    for filename, expected_hash in recorded_hashes.items():
        file_path = pred_tracks_dir / filename
        if not isinstance(expected_hash, str) or not file_path.is_file():
            return None
        try:
            raw_bytes = file_path.read_bytes()
            if hashlib.sha256(raw_bytes).hexdigest() != expected_hash:
                return None
            verified_arrays[filename] = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        except (OSError, ValueError, TypeError):
            return None

    cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for obj_id in expected["obj_ids"]:
        tracks = np.asarray(
            verified_arrays[_pred_track_path(pred_tracks_dir, obj_id).name],
            dtype=np.float32,
        )
        vis = np.asarray(
            verified_arrays[_pred_visibility_path(pred_tracks_dir, obj_id).name],
            dtype=bool,
        )
        if tracks.ndim != 3 or tracks.shape[2] != 2 or vis.shape != tracks.shape[:2]:
            return None
        cache[int(obj_id)] = (tracks, vis)
    return cache


def _matches_pred_tracks_provenance(
    pred_tracks_dir: Path,
    expected: Dict[str, Any],
) -> bool:
    return _load_verified_pred_tracks_cache(pred_tracks_dir, expected) is not None


def _resolve_pred_tracks_dir(
    args,
    obj_ids: List[int],
    *,
    expected_provenance: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    if args.pred_tracks_dir:
        return Path(args.pred_tracks_dir).expanduser().resolve()
    if expected_provenance is None:
        return None

    for candidate in _auto_pred_tracks_candidates(args):
        if _has_pred_tracks(candidate, obj_ids) and _matches_pred_tracks_provenance(
            candidate, expected_provenance
        ):
            return candidate
    return None


def _resolve_pred_tracks_with_cache(
    args,
    obj_ids: List[int],
    *,
    expected_provenance: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Path], Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]]]:
    if args.pred_tracks_dir:
        return Path(args.pred_tracks_dir).expanduser().resolve(), None
    if expected_provenance is None:
        return None, None

    for candidate in _auto_pred_tracks_candidates(args):
        if not _has_pred_tracks(candidate, obj_ids):
            continue
        verified_cache = _load_verified_pred_tracks_cache(candidate, expected_provenance)
        if verified_cache is not None:
            return candidate, verified_cache
    return None, None


def _save_track_visualization(
    output_dir: Path,
    obj_id: int,
    object_name: str,
    gt_tracks: np.ndarray,
    pred_tracks: np.ndarray,
    width: int,
    height: int,
    gt_visibility: Optional[np.ndarray] = None,
    scored_visibility: Optional[np.ndarray] = None,
) -> None:
    ensure_dir(output_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8 * height / max(width, 1)))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    title = f"{object_name} tracks"
    if gt_visibility is not None and scored_visibility is not None:
        title += (
            f" (scored pairs {int(scored_visibility.sum())}/"
            f"{int(gt_visibility.sum())})"
        )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.25)

    def finite_indices(points: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.isfinite(points[:, 0]) & np.isfinite(points[:, 1]))

    def draw_track(
        points: np.ndarray,
        color: str,
        linestyle: str,
        alpha: float,
    ) -> None:
        valid = finite_indices(points)
        if len(valid) == 0:
            return

        ax.plot(points[:, 0], points[:, 1], color=color, alpha=alpha, linewidth=1.4, linestyle=linestyle)

        start = points[valid[0]]
        end = points[valid[-1]]
        ax.scatter(start[0], start[1], color=color, marker="o", s=18, edgecolors="black", linewidths=0.35, zorder=4)
        ax.scatter(end[0], end[1], color=color, marker="x", s=28, linewidths=1.2, zorder=4)

        if len(valid) >= 2:
            arrow_from = points[valid[-2]]
            arrow_to = points[valid[-1]]
            ax.annotate(
                "",
                xy=(arrow_to[0], arrow_to[1]),
                xytext=(arrow_from[0], arrow_from[1]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "lw": 1.0,
                    "alpha": min(alpha + 0.2, 1.0),
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )

    for point_idx in range(gt_tracks.shape[0]):
        gt = gt_tracks[point_idx]
        pred = pred_tracks[point_idx]
        if scored_visibility is not None:
            visible = scored_visibility[point_idx].astype(bool)
            pred = pred.copy()
            pred[~visible] = np.nan

        draw_track(gt, "tab:green", "-", 0.45)
        draw_track(pred, "tab:red", "--", 0.45)

    ax.plot([], [], color="tab:green", label="GT")
    ax.plot([], [], color="tab:red", linestyle="--", label="Pred (scored pairs)")
    ax.scatter([], [], color="black", marker="o", s=18, label="start")
    ax.scatter([], [], color="black", marker="x", s=28, label="end")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"tracks_obj_{int(obj_id):04d}.png", dpi=180)
    plt.close(fig)


def _save_mask_qc(
    output_path: Path,
    frame_paths: List[Path],
    gt_masks_by_obj: Dict[int, List[np.ndarray]],
    pred_masks_by_obj: Dict[int, List[np.ndarray]],
    max_panels: int = 6,
) -> None:
    """Write a compact GT/prediction contour montage for metric auditing."""
    import cv2

    if not frame_paths or max_panels <= 0:
        return
    frame_indices = np.unique(
        np.linspace(
            0,
            len(frame_paths) - 1,
            min(max_panels, len(frame_paths)),
            dtype=np.int64,
        )
    )
    panels = []
    for frame_idx in frame_indices:
        image = cv2.imread(str(frame_paths[int(frame_idx)]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read aligned frame for mask QC: {frame_paths[int(frame_idx)]}")
        for masks in gt_masks_by_obj.values():
            contours, _ = cv2.findContours(
                masks[int(frame_idx)].astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
        for masks in pred_masks_by_obj.values():
            contours, _ = cv2.findContours(
                masks[int(frame_idx)].astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(image, contours, -1, (0, 0, 255), 2)
        cv2.putText(
            image,
            f"frame {int(frame_idx)}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        target_width = 480
        target_height = max(1, int(round(image.shape[0] * target_width / image.shape[1])))
        panels.append(cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA))

    columns = min(3, len(panels))
    rows = []
    blank = np.zeros_like(panels[0])
    for start in range(0, len(panels), columns):
        row = panels[start:start + columns]
        row.extend(blank.copy() for _ in range(columns - len(row)))
        rows.append(np.concatenate(row, axis=1))
    montage = np.concatenate(rows, axis=0)
    cv2.putText(
        montage,
        "GT: green   prediction: red",
        (12, montage.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    ensure_dir(output_path.parent)
    if not cv2.imwrite(str(output_path), montage):
        raise RuntimeError(f"Cannot write mask QC montage: {output_path}")


def _add_ate_metrics(
    per_frame_rows: List[Dict[str, Any]],
    gt_masks_by_obj: Dict[int, List[np.ndarray]],
    sample,
    tracking_frame_paths: List[Path],
    pred_fps: float,
    evaluated_frames: int,
    args,
    spatial_transform: SpatialTransform,
    visibility_gt_masks_by_obj: Optional[Dict[int, List[np.ndarray]]] = None,
) -> Dict[str, Any]:
    missing = [
        key
        for key in ["camera_intrinsics", "camera_extrinsics", "object_poses"]
        if key not in sample.metadata
    ]
    if missing:
        raise ValueError(
            "ATE requires GT camera intrinsics/extrinsics and per-frame object_poses. "
            f"Missing metadata keys: {missing}. Renderer-exported samples with only initial global_frame "
            "can run mask/depth/perceptual metrics, but need exported per-frame object poses for ATE."
        )

    gt_depths = load_gt_depth(sample, evaluated_frames)
    pred_tracks_space = getattr(args, "pred_tracks_space", "gt_aligned")
    override_tracks_fps = getattr(args, "pred_tracks_fps", None)
    if override_tracks_fps is not None and (not np.isfinite(override_tracks_fps) or override_tracks_fps <= 0):
        raise ValueError("--pred_tracks_fps must be finite and positive")
    ate_by_obj: Dict[int, float] = {}
    ate_rollout_by_obj: Dict[int, float] = {}
    errors_by_obj: Dict[int, np.ndarray] = {}
    gt_visible_pairs_by_obj: Dict[int, int] = {}
    gt_rollout_visible_pairs_by_obj: Dict[int, int] = {}
    joint_visible_pairs_by_obj: Dict[int, int] = {}
    joint_rollout_visible_pairs_by_obj: Dict[int, int] = {}
    obj_ids = sorted(int(obj_id) for obj_id in gt_masks_by_obj.keys())
    pred_video_path = Path(args.pred_video).expanduser().resolve()
    expected_provenance = (
        _build_pred_tracks_provenance(
            pred_video_path,
            sample,
            args.ate_points,
            spatial_transform,
            obj_ids,
            gt_masks_by_obj,
            getattr(args, "cotracker_checkpoint", None),
        )
        if not args.pred_tracks_dir and pred_video_path.is_file()
        else None
    )
    pred_tracks_dir, verified_cache = _resolve_pred_tracks_with_cache(
        args, obj_ids, expected_provenance=expected_provenance
    )
    if verified_cache is not None:
        precomputed_tracks = True
    elif pred_tracks_dir is not None:
        if (pred_tracks_dir / PRED_TRACKS_PROVENANCE_FILE).is_dir():
            raise ValueError(
                f"Expected a provenance file, found directory: "
                f"{pred_tracks_dir / PRED_TRACKS_PROVENANCE_FILE}"
            )
        for obj_id in obj_ids:
            for path in (
                _pred_track_path(pred_tracks_dir, obj_id),
                _pred_visibility_path(pred_tracks_dir, obj_id),
            ):
                if path.is_dir():
                    raise ValueError(f"Expected a track file, found directory: {path}")
        track_presence = [
            _pred_track_path(pred_tracks_dir, obj_id).is_file()
            for obj_id in obj_ids
        ]
        if any(track_presence) and not all(track_presence):
            raise ValueError(
                f"Predicted track directory is incomplete: {pred_tracks_dir}. "
                "Provide every requested obj_XXXX.npy file or none of them."
            )
        precomputed_tracks = bool(track_presence) and all(track_presence)
    else:
        precomputed_tracks = False
    explicit_precomputed = bool(args.pred_tracks_dir) and precomputed_tracks
    if (
        pred_tracks_space == "source_video"
        and not explicit_precomputed
    ):
        raise ValueError(
            "--pred_tracks_space source_video requires an explicit, complete "
            "--pred_tracks_dir. Tracks generated by this evaluator are already "
            "in GT-aligned coordinates."
        )
    pred_tracks_fps = (
        float(override_tracks_fps)
        if (explicit_precomputed and override_tracks_fps is not None)
        else float(pred_fps)
    )
    valid_region = spatial_transform.valid_target_mask()
    write_pred_tracks_dir = pred_tracks_dir or (Path(args.output_dir).expanduser().resolve() / "pred_tracks")
    ensure_dir(write_pred_tracks_dir)
    if not precomputed_tracks:
        for obj_id in obj_ids:
            for path in (
                _pred_track_path(write_pred_tracks_dir, obj_id),
                _pred_visibility_path(write_pred_tracks_dir, obj_id),
            ):
                if path.is_dir():
                    raise ValueError(f"Cannot write track file; path is a directory: {path}")
        stale_provenance = write_pred_tracks_dir / PRED_TRACKS_PROVENANCE_FILE
        if stale_provenance.is_dir():
            raise ValueError(f"Cannot write provenance file; path is a directory: {stale_provenance}")
        stale_provenance.unlink(missing_ok=True)
    track_files_sha256: Dict[str, str] = {}

    visibility_masks_by_obj = (
        gt_masks_by_obj if visibility_gt_masks_by_obj is None else visibility_gt_masks_by_obj
    )
    for obj_id, gt_masks in gt_masks_by_obj.items():
        pred_track_path = _pred_track_path(write_pred_tracks_dir, obj_id)
        visibility_path = _pred_visibility_path(write_pred_tracks_dir, obj_id)
        query_points = sample_mask_points(gt_masks[0], k=args.ate_points)
        if len(query_points) == 0:
            if not precomputed_tracks:
                empty_tracks = np.empty((0, len(tracking_frame_paths), 2), dtype=np.float32)
                empty_vis = np.empty((0, len(tracking_frame_paths)), dtype=bool)
                track_files_sha256[pred_track_path.name] = _save_npy_atomic_with_sha256(
                    pred_track_path, empty_tracks
                )
                track_files_sha256[visibility_path.name] = _save_npy_atomic_with_sha256(
                    visibility_path, empty_vis
                )
            ate_by_obj[obj_id] = float("nan")
            ate_rollout_by_obj[obj_id] = float("nan")
            errors_by_obj[obj_id] = np.full((0, evaluated_frames), np.nan)
            gt_visible_pairs_by_obj[obj_id] = 0
            gt_rollout_visible_pairs_by_obj[obj_id] = 0
            joint_visible_pairs_by_obj[obj_id] = 0
            joint_rollout_visible_pairs_by_obj[obj_id] = 0
            continue

        gt_tracks, gt_camera_depths = gt_point_trajectory_with_depth(
            query_points,
            gt_depths[0],
            sample.metadata,
            obj_id,
            evaluated_frames,
        )
        gt_visibility = gt_track_visibility(
            gt_tracks,
            gt_camera_depths,
            visibility_masks_by_obj[obj_id],
            gt_depths,
        )
        gt_visible_pairs_by_obj[obj_id] = int(gt_visibility.sum())
        gt_rollout_visible_pairs_by_obj[obj_id] = int(
            gt_visibility[:, args.rollout_start_frame:].sum()
        )

        if verified_cache is not None:
            pred_tracks_native, pred_visibility_native = verified_cache[int(obj_id)]
            _require_time_coverage(
                pred_tracks_native.shape[1],
                pred_tracks_fps,
                evaluated_frames,
                sample.fps,
                f"Prediction tracks for object {obj_id}",
            )
        elif precomputed_tracks:
            pred_tracks_native = load_pred_tracks(write_pred_tracks_dir, obj_id)
            _require_time_coverage(
                pred_tracks_native.shape[1],
                pred_tracks_fps,
                evaluated_frames,
                sample.fps,
                f"Prediction tracks for object {obj_id}",
            )
            if pred_tracks_space == "source_video":
                pred_tracks_native = spatial_transform.apply_points(pred_tracks_native)
            pred_visibility_native = (
                np.load(visibility_path).astype(bool)
                if visibility_path.exists()
                else None
            )
            if (
                pred_visibility_native is not None
                and pred_visibility_native.shape != pred_tracks_native.shape[:2]
            ):
                raise ValueError(
                    f"Prediction visibility for object {obj_id} has shape "
                    f"{pred_visibility_native.shape}; expected "
                    f"{pred_tracks_native.shape[:2]}"
                )
        else:
            q_in_bounds, q_px, q_py = point_in_bounds_pixel_coords(
                query_points, sample.width, sample.height
            )
            observable_init = q_in_bounds & valid_region[q_py, q_px]
            pred_tracks_native = np.full(
                (len(query_points), len(tracking_frame_paths), 2),
                np.nan,
                dtype=np.float32,
            )
            pred_visibility_native = np.zeros(
                (len(query_points), len(tracking_frame_paths)),
                dtype=bool,
            )
            if np.any(observable_init):
                tracked_sub, visible_sub = run_cotracker_on_frames(
                    tracking_frame_paths,
                    query_points[observable_init],
                    checkpoint=Path(args.cotracker_checkpoint) if args.cotracker_checkpoint else None,
                )
                tracked_arr = np.asarray(tracked_sub, dtype=np.float32)
                visible_arr = np.asarray(visible_sub, dtype=bool)
                observable_count = int(np.count_nonzero(observable_init))
                expected_tracks_shape = (observable_count, len(tracking_frame_paths), 2)
                expected_vis_shape = (observable_count, len(tracking_frame_paths))
                if tracked_arr.shape != expected_tracks_shape:
                    raise RuntimeError(
                        f"CoTracker returned tracks with shape {tracked_arr.shape} for obj_id={obj_id}; "
                        f"expected {expected_tracks_shape}"
                    )
                if visible_arr.shape != expected_vis_shape:
                    raise RuntimeError(
                        f"CoTracker returned visibility with shape {visible_arr.shape} for obj_id={obj_id}; "
                        f"expected {expected_vis_shape}"
                    )
                pred_tracks_native[observable_init] = tracked_arr
                pred_visibility_native[observable_init] = visible_arr
            track_files_sha256[pred_track_path.name] = _save_npy_atomic_with_sha256(
                pred_track_path, pred_tracks_native.astype(np.float32)
            )
            track_files_sha256[visibility_path.name] = _save_npy_atomic_with_sha256(
                visibility_path, pred_visibility_native.astype(bool)
            )

        pred_tracks = align_tracks_linear(
            pred_tracks_native,
            pred_tracks_fps,
            sample.fps,
            evaluated_frames,
        )
        if pred_visibility_native is None:
            pred_visibility = np.ones(pred_tracks.shape[:2], dtype=bool)
        else:
            pred_visibility = align_visibility_nearest(
                pred_visibility_native,
                pred_tracks_fps,
                sample.fps,
                evaluated_frames,
            )
        in_bounds, px, py = point_in_bounds_pixel_coords(
            pred_tracks, sample.width, sample.height
        )
        pred_visibility &= in_bounds & valid_region[py, px]
        joint_visibility = gt_visibility & pred_visibility
        joint_visible_pairs_by_obj[obj_id] = int(joint_visibility.sum())
        joint_rollout_visible_pairs_by_obj[obj_id] = int(
            joint_visibility[:, args.rollout_start_frame:].sum()
        )
        errors = normalized_track_errors(
            gt_tracks,
            pred_tracks,
            sample.height,
            visibility=joint_visibility,
        )
        errors_by_obj[obj_id] = errors
        ate_by_obj[obj_id] = ate_statistics(errors)["ate"]
        ate_rollout_by_obj[obj_id] = ate_statistics(
            errors[:, args.rollout_start_frame:]
        )["ate"]
        _save_track_visualization(
            Path(args.output_dir) / "visualizations",
            obj_id,
            next(
                (row.get("object_name", f"obj_{obj_id:04d}") for row in per_frame_rows if int(row["obj_id"]) == obj_id),
                f"obj_{obj_id:04d}",
            ),
            gt_tracks,
            pred_tracks,
            sample.width,
            sample.height,
            gt_visibility=gt_visibility,
            scored_visibility=joint_visibility,
        )

    if not precomputed_tracks and expected_provenance is not None:
        _save_json_atomic(
            write_pred_tracks_dir / PRED_TRACKS_PROVENANCE_FILE,
            {**expected_provenance, "track_files_sha256": track_files_sha256},
        )

    for row in per_frame_rows:
        obj_errors = errors_by_obj.get(int(row["obj_id"]))
        frame_idx = int(row["frame_idx"])
        row["ate"] = (
            float("nan")
            if obj_errors is None or frame_idx >= obj_errors.shape[1]
            else ate_statistics(obj_errors[:, frame_idx])["ate"]
        )

    all_errors = [errors.reshape(-1) for errors in errors_by_obj.values()]
    full_errors = np.concatenate(all_errors) if all_errors else np.array([])
    rollout_errors = [
        errors[:, args.rollout_start_frame:].reshape(-1)
        for errors in errors_by_obj.values()
    ]
    rollout_errors_flat = (
        np.concatenate(rollout_errors) if rollout_errors else np.array([])
    )
    full_stats = ate_statistics(full_errors)
    rollout_stats = ate_statistics(rollout_errors_flat)
    gt_visible_pairs = sum(gt_visible_pairs_by_obj.values())
    gt_rollout_visible_pairs = sum(gt_rollout_visible_pairs_by_obj.values())
    joint_visible_pairs = sum(joint_visible_pairs_by_obj.values())
    joint_rollout_visible_pairs = sum(
        joint_rollout_visible_pairs_by_obj.values()
    )

    def coverage(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else float("nan")

    full_reference_coverage = evaluated_frames == sample.num_frames

    def support_skill(errors: np.ndarray, reference_pairs: int) -> float:
        # An overlap-only window changes the reference denominator. Keep the
        # legacy raw ATE there, but do not label it a fixed-reference score.
        if not full_reference_coverage:
            return float("nan")
        return fixed_support_point_skill(errors, reference_pairs)

    return {
        "ate": full_stats["ate"],
        "ate_std": full_stats["ate_std"],
        "ate_valid_pairs": full_stats["valid_pairs"],
        "ate_h_rollout_mean": rollout_stats["ate"],
        "ate_rollout_valid_pairs": rollout_stats["valid_pairs"],
        "ate_gt_visible_pairs": gt_visible_pairs,
        "ate_rollout_gt_visible_pairs": gt_rollout_visible_pairs,
        "ate_fixed_support_skill_protocol": dict(FIXED_SUPPORT_POINT_SKILL_PROTOCOL),
        "ate_fixed_support_full_reference_coverage": full_reference_coverage,
        "ate_fixed_support_skill": support_skill(
            full_errors, gt_visible_pairs,
        ),
        "ate_fixed_support_skill_rollout": support_skill(
            rollout_errors_flat, gt_rollout_visible_pairs,
        ),
        "ate_fixed_support_skill_by_obj": {
            str(obj_id): support_skill(
                errors_by_obj[obj_id], gt_visible_pairs_by_obj[obj_id],
            )
            for obj_id in obj_ids
        },
        "ate_fixed_support_skill_rollout_by_obj": {
            str(obj_id): support_skill(
                errors_by_obj[obj_id][:, args.rollout_start_frame:],
                gt_rollout_visible_pairs_by_obj[obj_id],
            )
            for obj_id in obj_ids
        },
        "ate_visibility_coverage": coverage(
            joint_visible_pairs,
            gt_visible_pairs,
        ),
        "ate_visibility_coverage_rollout": coverage(
            joint_rollout_visible_pairs,
            gt_rollout_visible_pairs,
        ),
        "ate_by_obj": {str(k): v for k, v in ate_by_obj.items()},
        "ate_rollout_by_obj": {
            str(k): v for k, v in ate_rollout_by_obj.items()
        },
        "ate_visibility_coverage_by_obj": {
            str(obj_id): coverage(
                joint_visible_pairs_by_obj[obj_id],
                gt_visible_pairs_by_obj[obj_id],
            )
            for obj_id in obj_ids
        },
        "ate_visibility_coverage_rollout_by_obj": {
            str(obj_id): coverage(
                joint_rollout_visible_pairs_by_obj[obj_id],
                gt_rollout_visible_pairs_by_obj[obj_id],
            )
            for obj_id in obj_ids
        },
        "pred_tracks_dir": str(write_pred_tracks_dir),
        "pred_tracks_fps": pred_tracks_fps,
        "pred_tracks_space": (
            pred_tracks_space if explicit_precomputed else "gt_aligned_auto"
        ),
    }


def evaluate(args) -> Dict[str, Any]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_dir(output_dir)
    ensure_dir(output_dir / "visualizations")

    sample = load_gt_sample(Path(args.gt_sample_dir))
    obj_ids = [object_id(obj) for obj in sample.objects]
    if len(set(obj_ids)) != len(obj_ids):
        raise ValueError(f"GT metadata contains duplicate object IDs: {obj_ids}")
    if ("mask" in args.metrics or "ate" in args.metrics) and not obj_ids:
        raise ValueError("Rigid mask/ATE evaluation requires at least one GT object")
    obj_names = {object_id(obj): _object_name(obj) for obj in sample.objects}

    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".work_") as work_dir:
        work_root = Path(work_dir)
        pred_frames = extract_video_frames(Path(args.pred_video), work_root / "_pred_frames")
        spatial_transform = build_spatial_transform(
            pred_frames.width,
            pred_frames.height,
            sample.width,
            sample.height,
            policy=getattr(args, "spatial_policy", "strict"),
            aspect_ratio_tolerance=getattr(args, "aspect_ratio_tolerance", 1e-3),
        )
        spatial_metadata = write_spatial_transform_artifacts(
            spatial_transform,
            output_dir,
        )
        valid_region = spatial_transform.valid_target_mask()
        evaluated_frames = evaluated_frame_count(
            sample.num_frames,
            sample.fps,
            pred_frames.frame_count,
            pred_frames.fps,
        )
        if evaluated_frames == 0:
            raise RuntimeError("No overlapping frames between generated video and GT sample.")
        rollout_start_frame = int(getattr(args, "rollout_start_frame", 1))
        if rollout_start_frame < 0 or rollout_start_frame >= evaluated_frames:
            raise ValueError(
                "--rollout_start_frame must select at least one evaluated frame: "
                f"got {rollout_start_frame}, valid range is [0, {evaluated_frames - 1}]"
            )
        args.rollout_start_frame = rollout_start_frame

        tracking_frame_paths = transform_rgb_frames(
            pred_frames.frame_paths,
            spatial_transform,
            work_root / "prediction_frames_gt_space",
        )
        aligned_frame_paths = []
        if any(metric in args.metrics for metric in ("mask", "depth", "perceptual")):
            aligned_frame_paths = align_rgb_frames_linear(
                tracking_frame_paths,
                pred_frames.fps,
                sample.fps,
                evaluated_frames,
                work_root / "aligned_frames",
            )

        need_gt_masks = "mask" in args.metrics or "ate" in args.metrics
        gt_masks_by_obj = (
            {
                obj_id: load_gt_masks(sample, obj_id, evaluated_frames, require_complete=True)
                for obj_id in obj_ids
            }
            if need_gt_masks
            else {}
        )
        # ATE uses reference masks for query sampling and reference visibility only.
        # It does not need prediction masks or any region-based measurements.
        metric_gt_masks = {
            obj_id: [mask & valid_region for mask in masks]
            for obj_id, masks in gt_masks_by_obj.items()
        }

        per_frame_rows: List[Dict[str, Any]] = []
        summary: Dict[str, Any] = {
            "protocol": RIGID_EVALUATION_PROTOCOL,
            "preprocessing_protocol": SPATIAL_PREPROCESSING_PROTOCOL,
            "legacy_totals_enabled": bool(getattr(args, "legacy_totals", True)),
            "gt_sample_dir": str(sample.sample_dir),
            "pred_video": str(Path(args.pred_video).expanduser().resolve()),
            "gt_fps": sample.fps,
            "pred_fps": pred_frames.fps,
            "gt_num_frames": sample.num_frames,
            "pred_num_frames": pred_frames.frame_count,
            "evaluated_frames": evaluated_frames,
            "rollout_start_frame": rollout_start_frame,
            "evaluated_rollout_frames": evaluated_frames - rollout_start_frame,
            "metrics_requested": args.metrics,
            "spatial_transform": spatial_metadata,
        }

        if "mask" in args.metrics:
            if args.generated_masks_dir:
                generated_masks_dir = Path(args.generated_masks_dir).expanduser().resolve()
                require_complete_mask_sequence(
                    generated_masks_dir,
                    obj_ids,
                    pred_frames.frame_count,
                )
                gen_masks_raw = _load_generated_masks_from_dir(
                    generated_masks_dir,
                    obj_ids,
                    pred_frames.frame_count,
                    pred_frames.height,
                    pred_frames.width,
                )
            else:
                if not args.sam2_checkpoint or not args.sam2_model_cfg:
                    raise ValueError("Mask extraction requires --sam2_checkpoint and --sam2_model_cfg, or --generated_masks_dir.")

                first_masks = {
                    obj_id: spatial_transform.apply_target_mask_to_source(
                        gt_masks_by_obj[obj_id][0],
                        name=f"GT first-frame prompt obj_id={obj_id}",
                    )
                    for obj_id in obj_ids
                }
                gen_masks_raw = track_with_sam2(
                    work_root / "_pred_frames",
                    first_masks,
                    checkpoint=Path(args.sam2_checkpoint),
                    model_cfg=args.sam2_model_cfg,
                    output_mask_dir=output_dir / "generated_masks_raw",
                    prompt_mode=args.sam2_prompt,
                    mask_threshold=args.mask_threshold,
                )

            gen_masks_by_obj = _save_aligned_masks(
                gen_masks_raw,
                output_dir / "generated_masks",
                pred_frames.fps,
                sample.fps,
                evaluated_frames,
                spatial_transform,
            )

            per_frame_rows = _compute_mask_rows(
                gt_masks_by_obj,
                gen_masks_by_obj,
                obj_names,
                evaluated_frames,
                sample.fps,
                sample.height,
                sample.width,
                valid_region,
            )
            metric_pred_masks = {
                obj_id: [mask & valid_region for mask in masks]
                for obj_id, masks in gen_masks_by_obj.items()
            }
            _save_mask_qc(
                output_dir / "visualizations" / "mask_qc.png",
                aligned_frame_paths,
                metric_gt_masks,
                metric_pred_masks,
            )
        else:
            for frame_idx in range(evaluated_frames):
                if obj_ids:
                    for obj_id in obj_ids:
                        per_frame_rows.append({
                            "frame_idx": frame_idx,
                            "time_sec": frame_idx / sample.fps,
                            "obj_id": obj_id,
                            "object_name": obj_names.get(obj_id, f"obj_{obj_id:04d}"),
                        })
                else:
                    per_frame_rows.append({
                        "frame_idx": frame_idx,
                        "time_sec": frame_idx / sample.fps,
                    })

        if "ate" in args.metrics:
            summary.update(_add_ate_metrics(
                per_frame_rows,
                gt_masks_by_obj,
                sample,
                tracking_frame_paths,
                pred_frames.fps,
                evaluated_frames,
                args,
                spatial_transform,
                visibility_gt_masks_by_obj=metric_gt_masks,
            ))

        if "depth" in args.metrics:
            summary.update(_add_depth_metrics(
                per_frame_rows,
                sample,
                args,
                aligned_frame_paths,
                evaluated_frames,
                pred_frames.fps,
                spatial_transform,
            ))

        if "perceptual" in args.metrics:
            summary.update(_add_perceptual_metrics(
                per_frame_rows,
                sample,
                aligned_frame_paths,
                evaluated_frames,
                compute_lpips=not args.skip_lpips,
                valid_region=valid_region,
                tracking_frame_paths=tracking_frame_paths,
                pred_fps=pred_frames.fps,
            ))

    object_rows = _compute_object_rows(
        per_frame_rows,
        rollout_start_frame,
        include_mask_metrics="mask" in args.metrics,
    )
    if "ate" in args.metrics:
        ate_by_obj = summary.get("ate_by_obj", {})
        ate_rollout_by_obj = summary.get("ate_rollout_by_obj", {})
        ate_coverage_by_obj = summary.get(
            "ate_visibility_coverage_by_obj",
            {},
        )
        ate_rollout_coverage_by_obj = summary.get(
            "ate_visibility_coverage_rollout_by_obj",
            {},
        )
        for object_row in object_rows:
            key = str(int(object_row["obj_id"]))
            object_row["ate"] = ate_by_obj.get(key, float("nan"))
            object_row["ate_h_rollout_mean"] = ate_rollout_by_obj.get(
                key,
                float("nan"),
            )
            object_row["ate_visibility_coverage"] = (
                ate_coverage_by_obj.get(key, float("nan"))
            )
            object_row["ate_visibility_coverage_rollout"] = (
                ate_rollout_coverage_by_obj.get(key, float("nan"))
            )
            for field in ("ate_fixed_support_skill", "ate_fixed_support_skill_rollout"):
                object_row[field] = summary[field + "_by_obj"].get(key, float("nan"))
    if "mask" in args.metrics:
        summary.update({
            "iou": _frame_actor_mean(per_frame_rows, "iou"),
            "l2": _frame_actor_mean(per_frame_rows, "l2"),
            "dist": _frame_actor_mean(per_frame_rows, "l2"),
            "chamfer": _frame_actor_mean(per_frame_rows, "chamfer"),
            "iou_rollout_mean": _frame_actor_mean(
                per_frame_rows,
                "iou",
                rollout_start_frame,
            ),
            "centroid_l2_h_rollout_mean": _frame_actor_mean(
                per_frame_rows,
                "l2",
                rollout_start_frame,
            ),
            "chamfer_h_rollout_mean": _frame_actor_mean(
                per_frame_rows,
                "chamfer",
                rollout_start_frame,
            ),
            "mask_pair_coverage": _mask_pair_coverage(per_frame_rows),
            "mask_pair_coverage_rollout": _mask_pair_coverage(
                per_frame_rows,
                rollout_start_frame,
            ),
        })
    summary["objects"] = object_rows
    if {"mask", "ate"}.issubset(args.metrics) and getattr(args, "legacy_totals", True):
        summary["rigid_total_score_protocol"] = RIGID_TOTAL_SCORE_PROTOCOL
        summary.update(rigid_total_score(summary))

    fieldnames = sorted({key for row in per_frame_rows for key in row.keys()})
    write_csv(output_dir / "per_frame_metrics.csv", per_frame_rows, fieldnames)
    object_fieldnames = sorted({key for row in object_rows for key in row.keys()})
    write_csv(output_dir / "per_object_metrics.csv", object_rows, object_fieldnames)
    save_json(output_dir / "sample_metrics.json", summary)

    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate VidPhysOracle rigid-body metrics for one generated video."
    )
    parser.add_argument(
        "--gt_sample_dir",
        required=True,
        help="GT sample directory. Supports canonical metadata/rgb/masks/depth layout and renderer-exported rgb/depth/segmentation layout.",
    )
    parser.add_argument("--pred_video", required=True, help="Generated video to evaluate.")
    parser.add_argument("--output_dir", required=True, help="Directory for metrics and intermediate outputs.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["mask"],
        choices=["mask", "ate", "depth", "perceptual"],
        help=(
            "Independent metric groups to compute. 'ate' skips prediction "
            "masks/SAM2; GT reference data and point tracks are still required. "
            "Select 'mask ate' to also compute the rigid total."
        ),
    )
    parser.add_argument(
        "--rollout_start_frame",
        type=int,
        default=1,
        help=(
            "First GT frame used by rollout summaries and rigid_total_score. "
            "Raw iou/l2/chamfer/ate fields include frame 0."
        ),
    )

    parser.add_argument("--sam2_checkpoint", help="SAM2 checkpoint path for generated mask extraction.")
    parser.add_argument("--sam2_model_cfg", help="SAM2 YAML config for generated mask extraction.")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask", help="Use GT first-frame mask or bbox prompt.")
    parser.add_argument("--mask_threshold", type=float, default=0.0, help="SAM2 mask logit threshold.")
    parser.add_argument("--generated_masks_dir", help="Optional precomputed generated masks directory.")

    parser.add_argument("--pred_depth_dir", help="Optional precomputed generated depth directory with .npy/.tif/.tiff frame files.")
    parser.add_argument(
        "--pred_depth_fps",
        type=float,
        help=(
            "Temporal sampling rate of precomputed depth. Defaults to the "
            "prediction video's FPS; depth is linearly aligned to GT time."
        ),
    )
    parser.add_argument(
        "--pred_depth_space",
        choices=["source_video", "gt_aligned"],
        default="source_video",
        help=(
            "Coordinate space of --pred_depth_dir. source_video applies the "
            "shared spatial transform; gt_aligned accepts legacy maps already "
            "resampled to GT dimensions."
        ),
    )
    parser.add_argument("--video_depth_anything_dir", help="Optional local Video-Depth-Anything checkout for automatic generated depth.")
    parser.add_argument("--vda_checkpoint", help="Optional Video-Depth-Anything checkpoint path.")
    parser.add_argument("--vda_encoder", choices=["vits", "vitb", "vitl"], default="vitl", help="Video-Depth-Anything encoder.")
    parser.add_argument("--vda_metric", action="store_true", help="Use Video-Depth-Anything metric-depth checkpoint.")
    parser.add_argument("--vda_input_size", type=int, default=518, help="Video-Depth-Anything inference input size.")
    parser.add_argument("--vda_max_res", type=int, default=1280, help="Downscale generated frames before VDA if max side exceeds this value; <=0 disables.")
    parser.add_argument("--vda_fp32", action="store_true", help="Run Video-Depth-Anything in fp32 instead of fp16.")
    parser.add_argument(
        "--depth_max_valid",
        type=float,
        default=RIGIDBENCH_MAX_VALID_DEPTH,
        help="Exclude GT depth values at or above this threshold from SI-MSE; <=0 disables the limit.",
    )
    parser.add_argument("--pred_tracks_dir", help="Optional precomputed predicted tracks directory with obj_XXXX.npy files.")
    parser.add_argument(
        "--pred_tracks_space",
        choices=["source_video", "gt_aligned"],
        default="gt_aligned",
        help=(
            "Coordinate space of precomputed tracks. Automatic evaluator "
            "tracks are always GT-aligned."
        ),
    )
    parser.add_argument(
        "--pred_tracks_fps",
        type=float,
        help=(
            "Temporal sampling rate of precomputed tracks. Defaults to the "
            "prediction video's FPS; tracks are linearly aligned to GT time."
        ),
    )
    parser.add_argument("--cotracker_checkpoint", help="Optional CoTracker3 checkpoint.")
    parser.add_argument(
        "--ate_points",
        type=int,
        default=20,
        help="Maximum unique surface points sampled per object (official default: 20).",
    )
    parser.add_argument(
        "--skip_lpips",
        action="store_true",
        help="Compute SSIM and the RGB temporal baseline, skipping LPIPS.",
    )
    add_spatial_transform_args(parser)
    add_legacy_totals_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    summary = evaluate(args)
    print(f"Done. evaluated_frames={summary['evaluated_frames']}")
    print(f"Metrics written to: {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
