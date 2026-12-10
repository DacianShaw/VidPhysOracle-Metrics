"""Metrics for paired 2D soft-body mask rollouts."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from metrics_mask import fallback_penalty, mask_centroid, mask_iou, nanmean


SOFTBODY_EVALUATION_PROTOCOL = "softbody_2d_mask_v3"
SOFTBODY_METRIC_MODES = ("fullmetric", "minimal")

SOFTBODY_MINIMAL_AGGREGATE_KEYS = (
    "raw_iou_rollout_mean",
    "boundary_chamfer_h_rollout_mean",
    "boundary_hd95_h_rollout_mean",
)
SOFTBODY_FULL_AGGREGATE_KEYS = SOFTBODY_MINIMAL_AGGREGATE_KEYS + (
    "boundary_f1_h010_rollout_mean",
    "centroid_distance_h_rollout_mean",
    "height_curve_mae",
    "width_curve_mae",
    "area_curve_mae",
    "component_count_mae",
    "component_exact_match_rate",
    "topology_evaluable_frame_rate",
    "topology_violation_frame_rate",
    "object_missing_rate",
    "false_positive_rate",
)
SOFTBODY_LEGACY_SCORE_KEYS = (
    "softbody_geometry_score",
    "softbody_trajectory_score",
    "softbody_deformation_score",
    "softbody_dynamics_score",
    "softbody_integrity_score",
)

# Fixed protocol constants for the soft-body Unified Physical Consistency Score.
SOFTBODY_TOTAL_SCORE_PROTOCOL = {
    "name": "softbody_mask_total_v2",
    "required_metrics": [
        "raw_iou_rollout_mean",
        "boundary_f1_h010_rollout_mean",
        "centroid_distance_h_rollout_mean",
        "height_curve_mae",
        "width_curve_mae",
        "area_curve_mae",
        "object_missing_rate",
        "false_positive_rate",
    ],
    "conditionally_required_metrics": {
        "topology_violation_frame_rate": (
            "object_missing_rate + false_positive_rate < 1"
        ),
    },
    "boundary_tolerance_height_ratio": 0.01,
    "centroid_error_scale_height_ratio": 0.10,
    "deformation_curve_error_scale": 0.25,
    "category_weights": {
        "geometry": 0.50,
        "dynamics": 0.35,
        "integrity": 0.15,
    },
    "object_aggregation": "equal_weight_macro_mean_if_all_valid",
}


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")
    return mask.astype(bool)


def boundary_points(mask: np.ndarray) -> np.ndarray:
    """Return inner boundary points; pixels outside the image are background."""
    binary = _as_bool_mask(mask).astype(np.uint8)
    if not np.any(binary):
        return np.empty((0, 2), dtype=np.float64)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(
        binary, kernel, iterations=1,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    boundary = binary.astype(bool) & ~eroded.astype(bool)
    ys, xs = np.where(boundary)
    return np.column_stack([xs, ys]).astype(np.float64)


def _boundary_distances(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pred_points = boundary_points(pred_mask)
    gt_points = boundary_points(gt_mask)
    if len(pred_points) == 0 or len(gt_points) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    pred_to_gt = cKDTree(gt_points).query(pred_points, k=1)[0]
    gt_to_pred = cKDTree(pred_points).query(gt_points, k=1)[0]
    return pred_to_gt, gt_to_pred


def boundary_distance_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    height: int,
    width: int,
) -> Dict[str, float]:
    """Compute Boundary Chamfer and HD95 together without rebuilding trees."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    pred_mask = _as_bool_mask(pred_mask)
    gt_mask = _as_bool_mask(gt_mask)
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Boundary mask shapes differ: pred={pred_mask.shape}, gt={gt_mask.shape}"
        )
    if pred_mask.shape != (height, width):
        raise ValueError(
            f"Boundary mask shape {pred_mask.shape} does not match "
            f"height/width {(height, width)}"
        )
    pred_nonempty = bool(np.any(pred_mask))
    gt_nonempty = bool(np.any(gt_mask))
    if not pred_nonempty and not gt_nonempty:
        chamfer_px = float("nan")
        hd95_px = float("nan")
    elif not pred_nonempty or not gt_nonempty:
        chamfer_px = fallback_penalty(height, width) * height
        hd95_px = chamfer_px
    else:
        pred_to_gt, gt_to_pred = _boundary_distances(pred_mask, gt_mask)
        chamfer_px = 0.5 * (float(np.mean(pred_to_gt)) + float(np.mean(gt_to_pred)))
        hd95_px = max(
            float(np.percentile(pred_to_gt, 95)),
            float(np.percentile(gt_to_pred, 95)),
        )
    return {
        "boundary_chamfer_px": chamfer_px,
        "boundary_chamfer_h": chamfer_px / height,
        "boundary_hd95_px": hd95_px,
        "boundary_hd95_h": hd95_px / height,
    }


def boundary_chamfer_distance(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    height: int,
    width: int,
    normalized: bool = True,
) -> float:
    """Symmetric mean boundary distance.

    Unlike the legacy filled-mask Chamfer metric, this samples only the mask
    boundary and averages the two directed means with equal weight.
    """
    metrics = boundary_distance_metrics(pred_mask, gt_mask, height, width)
    return metrics["boundary_chamfer_h" if normalized else "boundary_chamfer_px"]


def boundary_hd95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    height: int,
    width: int,
    normalized: bool = True,
) -> float:
    """Robust symmetric 95th-percentile Hausdorff boundary distance."""
    metrics = boundary_distance_metrics(pred_mask, gt_mask, height, width)
    return metrics["boundary_hd95_h" if normalized else "boundary_hd95_px"]


def boundary_f_measure(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    height: int,
    *,
    tolerance_height_ratio: float = 0.01,
) -> float:
    """Boundary F1 after matching contour pixels within a fixed tolerance.

    Precision measures the fraction of predicted contour pixels near GT;
    recall measures the fraction of GT contour pixels recovered. The tolerance
    is a fraction of GT image height.
    """
    if height <= 0:
        raise ValueError("height must be positive")
    if tolerance_height_ratio < 0:
        raise ValueError("tolerance_height_ratio must be non-negative")

    pred_mask = _as_bool_mask(pred_mask)
    gt_mask = _as_bool_mask(gt_mask)
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Boundary mask shapes differ: pred={pred_mask.shape}, gt={gt_mask.shape}"
        )
    if pred_mask.shape[0] != height:
        raise ValueError(
            f"Boundary mask height {pred_mask.shape[0]} does not match height={height}"
        )

    pred_boundary = np.zeros(pred_mask.shape, dtype=np.uint8)
    gt_boundary = np.zeros(gt_mask.shape, dtype=np.uint8)
    pred_points = boundary_points(pred_mask)
    gt_points = boundary_points(gt_mask)
    if len(pred_points) == 0 and len(gt_points) == 0:
        return float("nan")
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 0.0

    pred_boundary[
        pred_points[:, 1].astype(np.int64), pred_points[:, 0].astype(np.int64)
    ] = 1
    gt_boundary[
        gt_points[:, 1].astype(np.int64), gt_points[:, 0].astype(np.int64)
    ] = 1
    radius = max(1, int(round(height * tolerance_height_ratio)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )
    pred_dilated = cv2.dilate(pred_boundary, kernel, iterations=1).astype(bool)
    gt_dilated = cv2.dilate(gt_boundary, kernel, iterations=1).astype(bool)
    precision = float(np.mean(gt_dilated[pred_boundary.astype(bool)]))
    recall = float(np.mean(pred_dilated[gt_boundary.astype(bool)]))
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def component_count(mask: np.ndarray, min_area_px: int = 1) -> int:
    """Count 8-connected foreground components above a fixed area threshold."""
    if min_area_px < 1:
        raise ValueError("min_area_px must be at least 1")
    binary = _as_bool_mask(mask).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return 0
    return int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= min_area_px))


def mask_geometry(mask: np.ndarray) -> Dict[str, Any]:
    binary = _as_bool_mask(mask)
    ys, xs = np.where(binary)
    if len(xs) == 0:
        return {
            "visible": False,
            "center_x_px": float("nan"),
            "center_y_px": float("nan"),
            "width_px": 0.0,
            "height_px": 0.0,
            "area_px": 0.0,
        }
    return {
        "visible": True,
        "center_x_px": float(xs.mean()),
        "center_y_px": float(ys.mean()),
        "width_px": float(xs.max() - xs.min() + 1),
        "height_px": float(ys.max() - ys.min() + 1),
        "area_px": float(len(xs)),
    }


def _ratio(value: float, baseline: float) -> float:
    if not np.isfinite(baseline) or baseline <= 0:
        return float("nan")
    return float(value / baseline)


def _finite_mean(values: Sequence[float]) -> float:
    return nanmean(list(values))


def _finite_max(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float(np.max(finite)) if finite.size else float("nan")


def _bounded_skill(value: float) -> float:
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(value, 0.0, 1.0))


def _error_skill(error: float, scale: float) -> float:
    if not np.isfinite(error) or scale <= 0:
        return float("nan")
    return float(math.exp(-max(float(error), 0.0) / scale))


def _complement_error_skill(error: float) -> float:
    """Map a bounded error to skill while preserving unavailable values."""
    if not np.isfinite(error):
        return float("nan")
    return 1.0 - float(np.clip(error, 0.0, 1.0))


def _rollout_rows(
    rows: Sequence[Dict[str, Any]],
    rollout_start_frame: int,
) -> Tuple[int, Sequence[Dict[str, Any]]]:
    start = int(rollout_start_frame)
    if start < 0 or start >= len(rows):
        raise ValueError(
            "rollout_start_frame must select at least one frame: "
            f"got {start}, valid range is [0, {len(rows) - 1}]"
        )
    return start, rows[start:]


def softbody_total_score(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Convert complementary fullmetric diagnostics into one 0--100 score.

    The hierarchy prevents correlated raw metrics from receiving independent
    weight: IoU and Boundary F1 form geometry; centroid and response curves form
    dynamics; disappearance and component mismatch form integrity. A weighted
    geometric mean requires competence in all three categories.
    """
    protocol = SOFTBODY_TOTAL_SCORE_PROTOCOL
    geometry = 0.5 * (
        _bounded_skill(summary.get("raw_iou_rollout_mean", float("nan")))
        + _bounded_skill(summary.get("boundary_f1_h010_rollout_mean", float("nan")))
    )
    trajectory = _error_skill(
        summary.get("centroid_distance_h_rollout_mean", float("nan")),
        protocol["centroid_error_scale_height_ratio"],
    )
    curve_values = np.asarray([
        summary.get("height_curve_mae", float("nan")),
        summary.get("width_curve_mae", float("nan")),
        summary.get("area_curve_mae", float("nan")),
    ], dtype=np.float64)
    curve_error = (
        float(np.mean(curve_values))
        if np.all(np.isfinite(curve_values))
        else float("nan")
    )
    deformation = _error_skill(
        curve_error,
        protocol["deformation_curve_error_scale"],
    )
    dynamics = math.sqrt(trajectory * deformation)
    # Missing and false-positive presence states are mutually exclusive for a
    # frame, so their sum is the rollout presence-mismatch rate. Using max()
    # would under-penalize a sequence that alternates between the two failures.
    missing_rate = float(summary.get("object_missing_rate", float("nan")))
    false_positive_rate = float(summary.get("false_positive_rate", float("nan")))
    if np.isfinite(missing_rate) and np.isfinite(false_positive_rate):
        visibility = _complement_error_skill(missing_rate + false_positive_rate)
    else:
        visibility = float("nan")
    topology = _complement_error_skill(
        summary.get("topology_violation_frame_rate", float("nan"))
    )
    # With no jointly visible frames, complete presence mismatch is an observed
    # zero-skill failure. Otherwise topology must be available rather than
    # silently changing the score's inputs.
    if visibility == 0.0:
        integrity = 0.0
    elif np.isfinite(visibility) and np.isfinite(topology):
        integrity = math.sqrt(max(visibility * topology, 0.0))
    else:
        integrity = float("nan")

    skills = {
        "softbody_geometry_score": geometry,
        "softbody_trajectory_score": trajectory,
        "softbody_deformation_score": deformation,
        "softbody_dynamics_score": dynamics,
        "softbody_integrity_score": integrity,
    }
    weights = protocol["category_weights"]
    required_categories = (
        "softbody_geometry_score",
        "softbody_dynamics_score",
        "softbody_integrity_score",
    )
    valid = all(np.isfinite(skills[key]) for key in required_categories)
    if not valid:
        total = float("nan")
    elif any(skills[key] <= 0.0 for key in required_categories):
        total = 0.0
    else:
        total = 100.0 * math.exp(
            weights["geometry"] * math.log(geometry)
            + weights["dynamics"] * math.log(dynamics)
            + weights["integrity"] * math.log(integrity)
        )
    skills["softbody_total_score"] = total
    skills["softbody_total_score_valid"] = bool(valid)
    return skills


def aggregate_softbody_total_scores(
    object_summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Equal-weight object macro average without dropping invalid objects."""
    valid = bool(object_summaries) and all(
        bool(row.get("softbody_total_score_valid", False))
        and np.isfinite(float(row.get("softbody_total_score", float("nan"))))
        for row in object_summaries
    )
    total = (
        float(np.mean([
            float(row["softbody_total_score"])
            for row in object_summaries
        ]))
        if valid
        else float("nan")
    )
    return {
        "softbody_total_score": total,
        "softbody_total_score_valid": valid,
    }


def _curve_stats(
    pred: np.ndarray,
    gt: np.ndarray,
    fps: float,
    frame_indices: np.ndarray,
    mode: str,
) -> Dict[str, float]:
    valid = np.isfinite(pred) & np.isfinite(gt)
    if not np.any(valid):
        return {
            "curve_mae": float("nan"),
            "peak_error": float("nan"),
            "peak_time_error_seconds": float("nan"),
            "final_error": float("nan"),
            "pred_peak": float("nan"),
            "gt_peak": float("nan"),
            "pred_peak_time_seconds": float("nan"),
            "gt_peak_time_seconds": float("nan"),
        }

    valid_pred = pred[valid]
    valid_gt = gt[valid]
    valid_frames = frame_indices[valid]
    extremum = np.argmin if mode == "min" else np.argmax
    pred_peak_pos = int(extremum(valid_pred))
    gt_peak_pos = int(extremum(valid_gt))
    pred_peak = float(valid_pred[pred_peak_pos])
    gt_peak = float(valid_gt[gt_peak_pos])
    pred_peak_time = float(valid_frames[pred_peak_pos] / fps)
    gt_peak_time = float(valid_frames[gt_peak_pos] / fps)
    final_pred = float(pred[-1])
    final_gt = float(gt[-1])
    final_error = (
        abs(final_pred - final_gt)
        if np.isfinite(final_pred) and np.isfinite(final_gt)
        else float("nan")
    )
    return {
        "curve_mae": float(np.mean(np.abs(valid_pred - valid_gt))),
        "peak_error": abs(pred_peak - gt_peak),
        "peak_time_error_seconds": abs(pred_peak_time - gt_peak_time),
        "final_error": final_error,
        "pred_peak": pred_peak,
        "gt_peak": gt_peak,
        "pred_peak_time_seconds": pred_peak_time,
        "gt_peak_time_seconds": gt_peak_time,
    }


def _event_from_curve_stats(
    name: str,
    stats: Dict[str, float],
    mode: str,
    amplitude_threshold: float,
) -> Dict[str, Any]:
    pred_peak = stats["pred_peak"]
    gt_peak = stats["gt_peak"]
    pred_amplitude = (1.0 - pred_peak) if mode == "min" else (pred_peak - 1.0)
    gt_amplitude = (1.0 - gt_peak) if mode == "min" else (gt_peak - 1.0)
    pred_exists = bool(np.isfinite(pred_amplitude) and pred_amplitude >= amplitude_threshold)
    gt_exists = bool(np.isfinite(gt_amplitude) and gt_amplitude >= amplitude_threshold)
    matched = pred_exists and gt_exists
    return {
        "name": name,
        "gt_exists": gt_exists,
        "pred_exists": pred_exists,
        "matched": matched,
        "missing": gt_exists and not pred_exists,
        "extra": pred_exists and not gt_exists,
        "gt_time_seconds": stats["gt_peak_time_seconds"] if gt_exists else None,
        "pred_time_seconds": stats["pred_peak_time_seconds"] if pred_exists else None,
        "time_error_seconds": stats["peak_time_error_seconds"] if matched else None,
    }


def summarize_events(events: Sequence[Dict[str, Any]], duration_seconds: float) -> Dict[str, Any]:
    if not np.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("duration_seconds must be finite and non-negative")
    matched = [event for event in events if event["matched"]]
    missing_count = sum(bool(event["missing"]) for event in events)
    extra_count = sum(bool(event["extra"]) for event in events)
    gt_count = sum(bool(event["gt_exists"]) for event in events)
    pred_count = sum(bool(event["pred_exists"]) for event in events)
    matched_errors = [float(event["time_error_seconds"]) for event in matched]
    penalized_errors = matched_errors + [float(duration_seconds)] * missing_count
    return {
        "events": list(events),
        "matched_event_time_mae_seconds": _finite_mean(matched_errors),
        "event_time_penalized_mae_seconds": _finite_mean(penalized_errors),
        "missing_event_rate": float(missing_count / gt_count) if gt_count else 0.0,
        "extra_event_rate": float(extra_count / pred_count) if pred_count else 0.0,
        "matched_event_count": len(matched),
        "missing_event_count": missing_count,
        "extra_event_count": extra_count,
        "gt_event_count": gt_count,
        "pred_event_count": pred_count,
    }


def match_annotated_events(
    gt_events: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    duration_seconds: float,
    *,
    gt_duration_seconds: Optional[float] = None,
    pred_duration_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Match explicitly annotated events by ``(obj_id, name, occurrence)``.

    Timestamps are validated against their source timeline durations
    (``gt_duration_seconds`` and ``pred_duration_seconds``, defaulting to
    ``duration_seconds``). Events strictly after ``duration_seconds`` are
    counted outside the evaluated interval instead of failing overlap-only runs.
    """
    duration = float(duration_seconds)
    if not np.isfinite(duration) or duration < 0:
        raise ValueError(f"duration_seconds must be finite and non-negative: {duration_seconds!r}")
    gt_limit = duration if gt_duration_seconds is None else float(gt_duration_seconds)
    pred_limit = duration if pred_duration_seconds is None else float(pred_duration_seconds)
    if not np.isfinite(gt_limit) or gt_limit + 1e-9 < duration:
        raise ValueError(f"gt_duration_seconds must be finite and >= duration_seconds: {gt_duration_seconds!r}")
    if not np.isfinite(pred_limit) or pred_limit + 1e-9 < duration:
        raise ValueError(f"pred_duration_seconds must be finite and >= duration_seconds: {pred_duration_seconds!r}")

    def key(event: Dict[str, Any]) -> Tuple[int, str, int]:
        return (
            int(event.get("obj_id", 1)),
            str(event["name"]),
            int(event.get("occurrence", 0)),
        )

    def event_time(event: Dict[str, Any], limit: float) -> float:
        if "time_seconds" in event:
            value = float(event["time_seconds"])
        elif "time_sec" in event:
            value = float(event["time_sec"])
        else:
            raise ValueError(f"Event is missing time_seconds/time_sec: {event}")
        if not np.isfinite(value) or value < 0 or value > limit + 1e-9:
            raise ValueError(
                f"Event time must be within [0, {limit}] seconds: {event}"
            )
        return min(value, limit)

    gt_all_by_key = {key(event): event for event in gt_events}
    pred_all_by_key = {key(event): event for event in pred_events}
    if len(gt_all_by_key) != len(gt_events):
        raise ValueError("Duplicate GT event keys")
    if len(pred_all_by_key) != len(pred_events):
        raise ValueError("Duplicate predicted event keys")

    gt_in_interval: Dict[Tuple[int, str, int], float] = {}
    gt_outside_count = 0
    for event_key, event in gt_all_by_key.items():
        t = event_time(event, gt_limit)
        if t <= duration + 1e-9:
            gt_in_interval[event_key] = min(t, duration)
        else:
            gt_outside_count += 1

    pred_in_interval: Dict[Tuple[int, str, int], float] = {}
    pred_outside_count = 0
    for event_key, event in pred_all_by_key.items():
        t = event_time(event, pred_limit)
        if t <= duration + 1e-9:
            pred_in_interval[event_key] = min(t, duration)
        else:
            pred_outside_count += 1

    rows = []
    for event_key in sorted(set(gt_in_interval) | set(pred_in_interval)):
        gt_time = gt_in_interval.get(event_key)
        pred_time = pred_in_interval.get(event_key)
        gt_exists = gt_time is not None
        pred_exists = pred_time is not None
        rows.append({
            "obj_id": event_key[0],
            "name": event_key[1],
            "occurrence": event_key[2],
            "gt_exists": gt_exists,
            "pred_exists": pred_exists,
            "matched": gt_exists and pred_exists,
            "missing": gt_exists and not pred_exists,
            "extra": pred_exists and not gt_exists,
            "gt_time_seconds": gt_time,
            "pred_time_seconds": pred_time,
            "time_error_seconds": abs(pred_time - gt_time) if gt_exists and pred_exists else None,
        })
    result = summarize_events(rows, duration)
    result["gt_events_outside_evaluated_interval"] = gt_outside_count
    result["pred_events_outside_evaluated_interval"] = pred_outside_count
    return result


def compute_softbody_sequence_metrics(
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    fps: float,
    rollout_start_frame: int = 1,
    min_component_area_ratio: float = 0.001,
    min_component_area_px: int = 4,
    event_amplitude_threshold: float = 0.02,
    metric_mode: str = "fullmetric",
    include_legacy_totals: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute 2D soft-body mask metrics and optional composite score."""
    if len(pred_masks) != len(gt_masks):
        raise ValueError(
            f"Mask sequence lengths differ: pred={len(pred_masks)}, "
            f"gt={len(gt_masks)}"
        )
    if not gt_masks:
        raise ValueError("Mask sequences must contain at least one frame")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if min_component_area_ratio < 0:
        raise ValueError("min_component_area_ratio must be non-negative")
    if min_component_area_px < 1:
        raise ValueError("min_component_area_px must be at least 1")
    if event_amplitude_threshold < 0:
        raise ValueError("event_amplitude_threshold must be non-negative")
    if metric_mode not in SOFTBODY_METRIC_MODES:
        raise ValueError(
            f"Unknown soft-body metric mode {metric_mode!r}; "
            f"expected one of {SOFTBODY_METRIC_MODES}"
        )

    gt_masks = [_as_bool_mask(mask) for mask in gt_masks]
    pred_masks = [_as_bool_mask(mask) for mask in pred_masks]
    shape = gt_masks[0].shape
    if any(mask.shape != shape for mask in [*gt_masks, *pred_masks]):
        raise ValueError("All masks must share one image shape")
    height, width = shape

    if metric_mode == "minimal":
        rows = []
        for frame_idx, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            rows.append({
                "frame_idx": frame_idx,
                "time_sec": frame_idx / fps,
                "raw_iou": mask_iou(pred_mask, gt_mask),
                **boundary_distance_metrics(
                    pred_mask, gt_mask, height, width
                ),
            })
        start, rollout_rows = _rollout_rows(rows, rollout_start_frame)
        return rows, {
            "num_frames": len(rows),
            "rollout_start_frame": start,
            "evaluated_rollout_frames": len(rollout_rows),
            "raw_iou_rollout_mean": _finite_mean(
                [row["raw_iou"] for row in rollout_rows]
            ),
            "boundary_chamfer_h_rollout_mean": _finite_mean(
                [row["boundary_chamfer_h"] for row in rollout_rows]
            ),
            "boundary_hd95_h_rollout_mean": _finite_mean(
                [row["boundary_hd95_h"] for row in rollout_rows]
            ),
        }

    initial_gt_area = int(np.sum(gt_masks[0]))
    component_area_threshold = max(
        int(min_component_area_px),
        int(round(initial_gt_area * float(min_component_area_ratio))),
    )

    pred_geometry = [mask_geometry(mask) for mask in pred_masks]
    gt_geometry = [mask_geometry(mask) for mask in gt_masks]
    pred_baseline = pred_geometry[0]
    gt_baseline = gt_geometry[0]

    rows: List[Dict[str, Any]] = []
    for frame_idx, (pred_mask, gt_mask, pred_geo, gt_geo) in enumerate(
        zip(pred_masks, gt_masks, pred_geometry, gt_geometry)
    ):
        pred_center = mask_centroid(pred_mask)
        gt_center = mask_centroid(gt_mask)
        if pred_center is None and gt_center is None:
            centroid_px = float("nan")
            centroid_dx_h = float("nan")
            centroid_dy_h = float("nan")
        elif pred_center is None or gt_center is None:
            centroid_px = fallback_penalty(height, width) * height
            centroid_dx_h = float("nan")
            centroid_dy_h = float("nan")
        else:
            delta = pred_center - gt_center
            centroid_px = float(np.linalg.norm(delta))
            centroid_dx_h = float(delta[0] / height)
            centroid_dy_h = float(delta[1] / height)

        pred_components = component_count(pred_mask, component_area_threshold)
        gt_components = component_count(gt_mask, component_area_threshold)
        boundary_metrics = boundary_distance_metrics(pred_mask, gt_mask, height, width)
        row: Dict[str, Any] = {
            "frame_idx": frame_idx,
            "time_sec": frame_idx / fps,
            "pred_visible": pred_geo["visible"],
            "gt_visible": gt_geo["visible"],
            "raw_iou": mask_iou(pred_mask, gt_mask),
            "centroid_distance_px": centroid_px,
            "centroid_distance_h": centroid_px / height,
            "centroid_dx_h": centroid_dx_h,
            "centroid_dy_h": centroid_dy_h,
            **boundary_metrics,
            "boundary_f1_h010": boundary_f_measure(
                pred_mask,
                gt_mask,
                height,
                tolerance_height_ratio=SOFTBODY_TOTAL_SCORE_PROTOCOL[
                    "boundary_tolerance_height_ratio"
                ],
            ),
            "pred_component_count": pred_components,
            "gt_component_count": gt_components,
            "component_count_error": abs(pred_components - gt_components),
            "component_exact_match": pred_components == gt_components,
            "object_missing": gt_geo["visible"] and not pred_geo["visible"],
            "false_positive": pred_geo["visible"] and not gt_geo["visible"],
        }
        row["topology_evaluable"] = bool(
            pred_geo["visible"] and gt_geo["visible"]
        )
        row["topology_violation"] = (
            pred_components != gt_components
            if row["topology_evaluable"]
            else None
        )
        for prefix, geometry, baseline in [
            ("pred", pred_geo, pred_baseline),
            ("gt", gt_geo, gt_baseline),
        ]:
            for field in ("width_px", "height_px", "area_px"):
                row[f"{prefix}_{field}"] = geometry[field]
                ratio_name = field.replace("_px", "_ratio")
                row[f"{prefix}_{ratio_name}"] = _ratio(geometry[field], baseline[field])
        rows.append(row)

    start, rollout_rows = _rollout_rows(rows, rollout_start_frame)
    summary: Dict[str, Any] = {
        "num_frames": len(rows),
        "rollout_start_frame": start,
        "evaluated_rollout_frames": len(rollout_rows),
        "component_min_area_px": component_area_threshold,
        "raw_iou_rollout_mean": _finite_mean([row["raw_iou"] for row in rollout_rows]),
        "boundary_chamfer_h_rollout_mean": _finite_mean(
            [row["boundary_chamfer_h"] for row in rollout_rows]
        ),
        "boundary_hd95_h_rollout_mean": _finite_mean(
            [row["boundary_hd95_h"] for row in rollout_rows]
        ),
        "boundary_f1_h010_rollout_mean": _finite_mean(
            [row["boundary_f1_h010"] for row in rollout_rows]
        ),
        "centroid_distance_h_rollout_mean": _finite_mean(
            [row["centroid_distance_h"] for row in rollout_rows]
        ),
        "centroid_distance_h_rollout_max": _finite_max(
            [row["centroid_distance_h"] for row in rollout_rows]
        ),
        "centroid_distance_h_final": rows[-1]["centroid_distance_h"],
        "component_count_mae": _finite_mean(
            [row["component_count_error"] for row in rollout_rows]
        ),
        "component_exact_match_rate": _finite_mean(
            [float(row["component_exact_match"]) for row in rollout_rows]
        ),
        "topology_evaluable_frame_rate": _finite_mean(
            [float(row["topology_evaluable"]) for row in rollout_rows]
        ),
        "topology_violation_frame_rate": _finite_mean([
            float(row["topology_violation"])
            for row in rollout_rows
            if row["topology_violation"] is not None
        ]),
        "object_missing_rate": _finite_mean(
            [float(row["object_missing"]) for row in rollout_rows]
        ),
        "false_positive_rate": _finite_mean(
            [float(row["false_positive"]) for row in rollout_rows]
        ),
    }

    curve_rows = rollout_rows
    curve_frame_indices = np.array([row["frame_idx"] for row in curve_rows], dtype=np.int64)
    curve_specs = {
        "height": "min",
        "width": "max",
        "area": "max",
    }
    curve_stats_by_name: Dict[str, Dict[str, float]] = {}
    for curve_name, mode in curve_specs.items():
        pred_curve = np.array(
            [row[f"pred_{curve_name}_ratio"] for row in curve_rows],
            dtype=np.float64,
        )
        gt_curve = np.array(
            [row[f"gt_{curve_name}_ratio"] for row in curve_rows],
            dtype=np.float64,
        )
        stats = _curve_stats(pred_curve, gt_curve, fps, curve_frame_indices, mode)
        curve_stats_by_name[curve_name] = stats
        for stat_name, value in stats.items():
            summary[f"{curve_name}_{stat_name}"] = value

    duration_seconds = (len(rows) - 1) / fps
    derived_events = [
        _event_from_curve_stats(
            "max_compression", curve_stats_by_name["height"], "min", event_amplitude_threshold
        ),
        _event_from_curve_stats(
            "max_width", curve_stats_by_name["width"], "max", event_amplitude_threshold
        ),
        _event_from_curve_stats(
            "max_area", curve_stats_by_name["area"], "max", event_amplitude_threshold
        ),
    ]
    summary["derived_event_metrics"] = summarize_events(derived_events, duration_seconds)
    if include_legacy_totals:
        summary.update(softbody_total_score(summary))
    return rows, summary
