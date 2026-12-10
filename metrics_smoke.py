"""Smoke observables: renderer opacity reference vs. binary predicted support."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from metrics_fluid import compute_fluid_sequence_metrics, observation_anchors
from metrics_softbody import _curve_stats


SMOKE_METRIC_PROTOCOL = "smoke_opacity_levelset_v2"
SMOKE_OPACITY_FLOOR = 0.002
SMOKE_OPACITY_SATURATION = 0.999
SMOKE_SUPPORT_THRESHOLDS = (0.10, 0.25, 0.50)
# Principal level set (0.25); 0.10 and 0.50 provide the reported threshold
# sensitivity matrix. The default SAM2 frame-0 prompt uses the same level set.
SMOKE_PRINCIPAL_THRESHOLD = 0.25
SMOKE_OBSERVER_THRESHOLD = SMOKE_PRINCIPAL_THRESHOLD
SMOKE_SPREAD_ONSET_RATIO = 0.10
# Copied without suffix for the principal threshold so benchmark tables have
# one column per observable; the suffixed keys remain the full record.
SMOKE_PRINCIPAL_KEYS = (
    "raw_iou_rollout_mean",
    "occupancy_fss_s02h_rollout_mean",
    "occupancy_fss_s10h_rollout_mean",
    "temporal_change_fss_s02h_rollout_mean",
    "temporal_change_fss_s10h_rollout_mean",
    "centroid_trajectory_error_h_mean",
    "projected_area_curve_mae",
    "spread_rms_h_curve_mae",
    "top_h_curve_mae",
    "spread_onset_time_error_seconds",
    "spread_onset_missing",
    "spread_onset_extra",
)

# Keys of the per-threshold fluid summary that do not depend on the threshold.
_FLUID_SHARED_KEYS = ("num_frames", "rollout_start_frame", "evaluated_rollout_frames")


# Smoke Unified Physical Consistency Score (Eq. 11). The serialized "status"
# field is preserved for protocol-equality compatibility with downstream tools.
SMOKE_TOTAL_SCORE_PROTOCOL = {
    "name": "smoke_support_total_v2",
    "status": "experimental",
    "principal_threshold": 0.25,
    "rollout_start_frame": 1,
    "spatial_metrics": ["raw_iou_rollout_mean", "occupancy_fss_s10h_rollout_mean"],
    "temporal_metric": "temporal_change_fss_s10h_rollout_mean",
    "spatial_aggregation": "equal_weight_arithmetic_mean",
    "category_aggregation": "geometric_mean",
    "category_weights": {"spatial": 0.5, "temporal": 0.5},
    "scale_h": 0.10,
    "temporal_visibility": "common_observable_endpoints",
    "range": [0.0, 100.0],
    "eligibility": "full_gt_rollout_visible_gt_and_gt_change_on_matched_intervals",
    "missing_terms": "invalid_no_reweighting",
}


def compute_smoke_total_score(
    summary: Dict[str, Any], *, gt_visible_frame_count: int,
    gt_change_transition_count: int, full_reference_coverage: bool,
) -> Dict[str, Any]:
    """Combine native [0,1] smoke skills into the 0-100 smoke composite score.

    Counts must come from observable GT support at 0.25, after the same exclusions
    as the metrics. Change counts use matched prediction-observation intervals
    within their common observable region, not predicted masks or their event counts.
    All-static/all-empty reference or
    partial clips are unscoreable; a frozen prediction against changing GT can
    receive a valid zero. No unavailable term is replaced or reweighted.
    """
    for count in (gt_visible_frame_count, gt_change_transition_count):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("GT eligibility counts must be nonnegative integers")
    if not isinstance(full_reference_coverage, (bool, np.bool_)):
        raise ValueError("full_reference_coverage must be a bool")
    result = {
        "smoke_total_score_enabled": True,
        "smoke_total_score": None,
        "smoke_total_score_valid": False,
        "smoke_total_score_reason": None,
        "smoke_total_score_protocol": deepcopy(SMOKE_TOTAL_SCORE_PROTOCOL),
        "smoke_spatial_score": None,
        "smoke_temporal_score": None,
        "smoke_score_gt_visible_frame_count": int(gt_visible_frame_count),
        "smoke_score_gt_change_transition_count": int(gt_change_transition_count),
        "smoke_score_full_reference_coverage": bool(full_reference_coverage),
    }
    if summary.get("protocol") != SMOKE_METRIC_PROTOCOL:
        reason = "unsupported_metric_protocol"
    elif summary.get("principal_threshold") != 0.25 or 0.25 not in (summary.get("support_thresholds") or []):
        reason = "unsupported_reference_threshold"
    elif summary.get("rollout_start_frame") != 1:
        reason = "unsupported_rollout_start"
    elif not full_reference_coverage:
        reason = "incomplete_gt_rollout"
    elif gt_visible_frame_count == 0:
        reason = "no_visible_gt_rollout"
    elif gt_change_transition_count == 0:
        reason = "no_gt_support_change"
    else:
        reason = None
    if reason is not None:
        result["smoke_total_score_reason"] = reason
        return result
    keys = [*SMOKE_TOTAL_SCORE_PROTOCOL["spatial_metrics"], SMOKE_TOTAL_SCORE_PROTOCOL["temporal_metric"]]
    values = [summary.get(key) for key in keys]
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value) or not 0.0 <= value <= 1.0
        for value in values
    ):
        result["smoke_total_score_reason"] = "invalid_required_metric"
        return result
    spatial = float((values[0] + values[1]) / 2.0)
    temporal = float(values[2])
    result.update({
        "smoke_total_score": float(100.0 * np.sqrt(spatial * temporal)),
        "smoke_total_score_valid": True,
        "smoke_total_score_reason": "ok",
        "smoke_spatial_score": spatial,
        "smoke_temporal_score": temporal,
    })
    return result


def threshold_suffix(threshold: float) -> str:
    """Name a level set by its threshold in hundredths, e.g. 0.10 -> t010."""
    return f"t{int(round(float(threshold) * 100)):03d}"


def validate_thresholds(thresholds: Sequence[float]) -> Tuple[float, ...]:
    values = tuple(float(value) for value in thresholds)
    if not values or any(not np.isfinite(value) or not 0.0 < value < 1.0 for value in values):
        raise ValueError("Support thresholds must be finite and strictly inside (0, 1)")
    if list(values) != sorted(values) or len({threshold_suffix(v) for v in values}) != len(values):
        raise ValueError("Support thresholds must be strictly increasing and distinct at 0.01 resolution")
    return values


def _as_alpha(field: np.ndarray) -> np.ndarray:
    alpha = np.asarray(field, dtype=np.float32)
    if alpha.ndim != 2 or not alpha.size:
        raise ValueError(f"Expected a nonempty 2D opacity field, got shape {alpha.shape}")
    if not np.all(np.isfinite(alpha)) or float(alpha.min()) < 0.0 or float(alpha.max()) > 1.0:
        raise ValueError("Opacity values must be finite and within [0, 1]")
    return alpha


def _as_support(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size:
        raise ValueError(f"Expected a nonempty 2D support mask, got shape {mask.shape}")
    return mask.astype(bool)


def optical_depth(alpha: np.ndarray, saturation: float = SMOKE_OPACITY_SATURATION) -> np.ndarray:
    """Beer-Lambert optical depth -ln(1 - alpha), with opacity clipped at ``saturation``."""
    alpha = _as_alpha(alpha)
    if not np.isfinite(saturation) or not 0.0 < saturation < 1.0:
        raise ValueError("saturation must lie strictly inside (0, 1)")
    return -np.log1p(-np.minimum(alpha, np.float32(saturation)))


def field_geometry(alpha: np.ndarray, height: int) -> Dict[str, float]:
    """Weighted centroid and RMS spread radius of a nonnegative field, in units of H."""
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim != 2 or not alpha.size or height <= 0:
        raise ValueError("field_geometry expects a nonempty 2D field and positive height")
    nan = float("nan")
    total = float(alpha.sum(dtype=np.float64))
    if total <= 0.0:
        return {"centroid_x_h": nan, "centroid_y_h": nan, "spread_rms_h": nan}
    column = alpha.sum(axis=0, dtype=np.float64)
    row = alpha.sum(axis=1, dtype=np.float64)
    xs = np.arange(alpha.shape[1], dtype=np.float64)
    ys = np.arange(alpha.shape[0], dtype=np.float64)
    cx = float((column * xs).sum() / total)
    cy = float((row * ys).sum() / total)
    second = float((column * xs ** 2).sum() / total + (row * ys ** 2).sum() / total) - cx ** 2 - cy ** 2
    return {
        "centroid_x_h": cx / height,
        "centroid_y_h": cy / height,
        "spread_rms_h": float(np.sqrt(max(second, 0.0)) / height),
    }


def support_geometry(mask: np.ndarray, height: int) -> Dict[str, float]:
    """Area fraction, centroid, RMS spread and top height of a binary support."""
    mask = _as_support(mask)
    geometry = field_geometry(mask.astype(np.float32), height)
    rows = np.flatnonzero(mask.any(axis=1))
    geometry["area"] = float(np.count_nonzero(mask) / mask.size)
    geometry["top_h"] = float((height - rows.min()) / height) if rows.size else float("nan")
    return geometry


def spread_onset_frame(values: Sequence[float], start: int, ratio: float) -> Optional[int]:
    """First frame at or after ``start`` whose value exceeds the start value by ``ratio``."""
    array = np.asarray(values, dtype=np.float64)
    if not 0 <= start < array.size or not np.isfinite(array[start]) or array[start] <= 0.0:
        return None
    tail = array[start:]
    above = np.flatnonzero(np.isfinite(tail) & (tail > array[start] * (1.0 + ratio)))
    return int(start + above[0]) if above.size else None


def _onset_event(
    pred_curve: Sequence[float], gt_curve: Sequence[float], start: int, ratio: float, fps: float,
) -> Dict[str, Any]:
    gt_frame = spread_onset_frame(gt_curve, start, ratio)
    pred_frame = spread_onset_frame(pred_curve, start, ratio)
    matched = gt_frame is not None and pred_frame is not None
    return {
        "gt_onset_frame": gt_frame,
        "pred_onset_frame": pred_frame,
        "gt_onset_time_seconds": None if gt_frame is None else gt_frame / fps,
        "pred_onset_time_seconds": None if pred_frame is None else pred_frame / fps,
        "matched": matched,
        "missing": gt_frame is not None and pred_frame is None,
        "extra": gt_frame is None and pred_frame is not None,
        "time_error_seconds": abs(pred_frame - gt_frame) / fps if matched else None,
    }


def _curve_summary(name: str, pred: np.ndarray, gt: np.ndarray, fps: float, frames: np.ndarray) -> Dict[str, float]:
    stats = _curve_stats(pred, gt, fps, frames, mode="max")
    return {
        f"{name}_curve_mae": stats["curve_mae"],
        f"{name}_peak_error": stats["peak_error"],
        f"{name}_peak_time_error_seconds": stats["peak_time_error_seconds"],
        f"{name}_final_error": stats["final_error"],
    }


def compute_smoke_sequence_metrics(
    pred_support: Sequence[np.ndarray],
    gt_alpha: Sequence[np.ndarray],
    fps: float,
    rollout_start_frame: int = 1,
    support_thresholds: Sequence[float] = SMOKE_SUPPORT_THRESHOLDS,
    principal_threshold: float = SMOKE_PRINCIPAL_THRESHOLD,
    onset_ratio: float = SMOKE_SPREAD_ONSET_RATIO,
    saturation: float = SMOKE_OPACITY_SATURATION,
    presence_area_ratio: float = 0.0001,
    presence_area_px: int = 4,
    min_component_area_ratio: float = 0.001,
    min_component_area_px: int = 4,
    pred_observation_indices: Optional[Sequence[int]] = None,
    include_total_score: bool = False,
    full_reference_coverage: bool = True,
    valid_masks: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score a binary support sequence against a renderer opacity sequence.

    Rows carry one entry per (threshold, frame).  The summary carries the fluid
    mask summary per threshold with a ``_tNNN`` suffix, spread/top curve errors,
    the spread-onset event, threshold-independent reference-field amplitude, and
    unsuffixed copies of ``SMOKE_PRINCIPAL_KEYS`` for ``principal_threshold``,
    which must be one of ``support_thresholds``. ``include_total_score`` adds the
    0-100 ``smoke_support_total_v2`` composite without changing any other metric. Callers scoring
    a prefix of a longer reference must pass ``full_reference_coverage=False``.
    ``valid_masks`` declares per-frame observable pixels. Spatial masks and
    opacity are excluded per frame; temporal changes use the intersection of
    observability at the matched endpoints, so moving occluders are not motion.
    """
    if len(pred_support) != len(gt_alpha):
        raise ValueError(
            f"Sequence lengths differ: pred={len(pred_support)}, gt={len(gt_alpha)}"
        )
    if not gt_alpha:
        raise ValueError("Sequences must contain at least one frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not isinstance(rollout_start_frame, (int, np.integer)) or not 0 <= rollout_start_frame < len(gt_alpha):
        raise ValueError("rollout_start_frame must leave at least one evaluated frame")
    if not np.isfinite(onset_ratio) or onset_ratio <= 0:
        raise ValueError("onset_ratio must be finite and positive")
    thresholds = validate_thresholds(support_thresholds)
    if not np.isfinite(principal_threshold) or float(principal_threshold) not in thresholds:
        raise ValueError("principal_threshold must be one of support_thresholds")
    principal = threshold_suffix(principal_threshold)

    gt_alpha = [_as_alpha(field) for field in gt_alpha]
    pred_support = [_as_support(mask) for mask in pred_support]
    shape = gt_alpha[0].shape
    if any(array.shape != shape for array in [*gt_alpha, *pred_support]):
        raise ValueError("All fields and masks must share one image shape")
    if valid_masks is not None:
        valid_masks = [_as_support(mask) for mask in valid_masks]
        if len(valid_masks) != len(gt_alpha) or any(mask.shape != shape for mask in valid_masks):
            raise ValueError("valid_masks must have one matching mask per frame")
        gt_alpha = [field * valid for field, valid in zip(gt_alpha, valid_masks)]
        pred_support = [mask & valid for mask, valid in zip(pred_support, valid_masks)]
    height = shape[0]
    start = int(rollout_start_frame)
    frames = np.arange(len(gt_alpha))

    field_rows = []
    for field in gt_alpha:
        geometry = field_geometry(field, height)
        field_rows.append({
            "gt_field_mean_opacity": float(field.mean(dtype=np.float64)),
            "gt_field_mean_optical_depth": float(optical_depth(field, saturation).mean(dtype=np.float64)),
            "gt_field_saturated_fraction": float(np.count_nonzero(field >= saturation) / field.size),
            "gt_field_centroid_x_h": geometry["centroid_x_h"],
            "gt_field_centroid_y_h": geometry["centroid_y_h"],
            "gt_field_spread_rms_h": geometry["spread_rms_h"],
        })
    pred_geometry = [support_geometry(mask, height) for mask in pred_support]

    def ratio_to_initial(key: str, reducer) -> float:
        initial = field_rows[0][key]
        values = [row[key] for row in field_rows[start:]]
        return float(reducer(values) / initial) if initial > 0 else float("nan")

    summary: Dict[str, Any] = {
        "protocol": SMOKE_METRIC_PROTOCOL,
        "prediction_observer": "binary_visible_support",
        "temporal_change_visibility": "common_observable_endpoints",
        "num_frames": len(gt_alpha),
        "rollout_start_frame": start,
        "evaluated_rollout_frames": len(gt_alpha) - start,
        "support_thresholds": list(thresholds),
        "principal_threshold": float(principal_threshold),
        "spread_onset_ratio": float(onset_ratio),
        "opacity_saturation": float(saturation),
        "gt_field_mean_opacity_initial": field_rows[0]["gt_field_mean_opacity"],
        "gt_field_mean_opacity_final_ratio": ratio_to_initial("gt_field_mean_opacity", lambda v: v[-1]),
        "gt_field_mean_optical_depth_initial": field_rows[0]["gt_field_mean_optical_depth"],
        "gt_field_optical_depth_final_ratio": ratio_to_initial("gt_field_mean_optical_depth", lambda v: v[-1]),
        "gt_field_optical_depth_rollout_min_ratio": ratio_to_initial("gt_field_mean_optical_depth", min),
        "gt_field_optical_depth_rollout_max_ratio": ratio_to_initial("gt_field_mean_optical_depth", max),
        "gt_field_saturated_fraction_max": max(row["gt_field_saturated_fraction"] for row in field_rows),
        "gt_field_spread_rms_h_initial": field_rows[0]["gt_field_spread_rms_h"],
        "gt_field_spread_rms_h_final": field_rows[-1]["gt_field_spread_rms_h"],
    }

    rows: List[Dict[str, Any]] = []
    pred_spread = np.array([g["spread_rms_h"] for g in pred_geometry], dtype=np.float64)
    pred_top = np.array([g["top_h"] for g in pred_geometry], dtype=np.float64)
    for threshold in thresholds:
        suffix = threshold_suffix(threshold)
        gt_support = [field > threshold for field in gt_alpha]
        fluid_rows, fluid_summary = compute_fluid_sequence_metrics(
            pred_support, gt_support, fps,
            rollout_start_frame=start,
            presence_area_ratio=presence_area_ratio,
            presence_area_px=presence_area_px,
            min_component_area_ratio=min_component_area_ratio,
            min_component_area_px=min_component_area_px,
            metric_mode="fullmetric",
            pred_observation_indices=pred_observation_indices,
            temporal_valid_masks=valid_masks,
        )
        gt_geometry = [support_geometry(mask, height) for mask in gt_support]
        for frame_idx, row in enumerate(fluid_rows):
            pred_geo, gt_geo = pred_geometry[frame_idx], gt_geometry[frame_idx]
            row.update({
                "support_threshold": float(threshold),
                "pred_spread_rms_h": pred_geo["spread_rms_h"],
                "gt_spread_rms_h": gt_geo["spread_rms_h"],
                "spread_rms_h_abs_error": abs(pred_geo["spread_rms_h"] - gt_geo["spread_rms_h"]),
                "pred_top_h": pred_geo["top_h"],
                "gt_top_h": gt_geo["top_h"],
                "top_h_abs_error": abs(pred_geo["top_h"] - gt_geo["top_h"]),
                **field_rows[frame_idx],
            })
            rows.append(row)
        gt_spread = np.array([g["spread_rms_h"] for g in gt_geometry], dtype=np.float64)
        gt_top = np.array([g["top_h"] for g in gt_geometry], dtype=np.float64)
        for key, value in fluid_summary.items():
            if key not in _FLUID_SHARED_KEYS:
                summary[f"{key}_{suffix}"] = value
        for name, pred_curve, gt_curve in (("spread_rms_h", pred_spread, gt_spread), ("top_h", pred_top, gt_top)):
            stats = _curve_summary(name, pred_curve[start:], gt_curve[start:], fps, frames[start:])
            summary.update({f"{key}_{suffix}": value for key, value in stats.items()})
        event = _onset_event(pred_spread, gt_spread, start, onset_ratio, fps)
        summary.update({f"spread_onset_{key}_{suffix}": value for key, value in event.items()})
    for key in SMOKE_PRINCIPAL_KEYS:
        summary[key] = summary[f"{key}_{principal}"]
    if include_total_score:
        total_gt = [field > 0.25 for field in gt_alpha]
        _, anchors = observation_anchors(len(total_gt), pred_observation_indices)
        summary.update(compute_smoke_total_score(
            summary,
            gt_visible_frame_count=sum(bool(np.any(mask)) for mask in total_gt[start:]),
            gt_change_transition_count=sum(
                bool(np.any(
                    (total_gt[t] ^ total_gt[anchors[t]])
                    if valid_masks is None else
                    (total_gt[t] ^ total_gt[anchors[t]]) & valid_masks[t] & valid_masks[anchors[t]]
                ))
                for t in range(start, len(total_gt)) if anchors[t] is not None
            ),
            full_reference_coverage=full_reference_coverage,
        ))
    return rows, summary
