"""Metrics for paired 2D fluid-mask rollouts."""

from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from metrics_mask import fallback_penalty, mask_centroid, mask_iou, nanmean
from metrics_softbody import boundary_distance_metrics


FLUID_METRIC_MODES = ("fullmetric", "minimal")
FLUID_KINDS = ("unspecified", "liquid", "smoke")
FLUID_METRIC_PROTOCOL = "fluid_2d_mask_v5"

# Fixed protocol constants for the liquid Unified Physical Consistency Score.
FLUID_TOTAL_SCORE_PROTOCOL = {
    "name": "fluid_mask_total_v1",
    "spatial_families": {
        "region": ["raw_iou_rollout_mean"],
        "boundary": ["boundary_iou_d005h_rollout_mean", "boundary_iou_d010h_rollout_mean"],
        "occupancy": ["occupancy_fss_s02h_rollout_mean", "occupancy_fss_s10h_rollout_mean"],
    },
    "temporal_metrics": [
        "temporal_change_fss_s02h_rollout_mean",
        "temporal_change_fss_s10h_rollout_mean",
    ],
    "category_weights": {"spatial": 0.5, "temporal": 0.5},
    "scale_aggregation": "arithmetic_mean",
    "spatial_family_aggregation": "equal_weight_arithmetic_mean",
    "category_aggregation": "geometric_mean",
    "object_aggregation": "equal_weight_macro_mean_if_all_valid",
    "eligibility": "declared_liquid_full_gt_coverage_visible_gt_and_gt_change",
}


def compute_fluid_total_score(
    summary: Dict[str, Any], *, fluid_kind: str,
    gt_visible_frame_count: int, gt_change_transition_count: int,
    full_reference_coverage: bool = True,
) -> Dict[str, Any]:
    """Combine existing rollout skills, without modifying any raw metric.

    GT-only eligibility prevents prediction errors from making an unobservable
    clip scoreable. Static/empty GT, smoke and incomplete clips receive no total;
    a frozen/missing prediction against a moving GT is an observed zero instead.
    """
    if fluid_kind not in FLUID_KINDS:
        raise ValueError(f"Unknown fluid kind: {fluid_kind!r}")
    for count in (gt_visible_frame_count, gt_change_transition_count):
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("GT eligibility counts must be nonnegative integers")
    if not isinstance(full_reference_coverage, (bool, np.bool_)):
        raise ValueError("full_reference_coverage must be a bool")
    result = {
        "fluid_total_score": None,
        "fluid_total_score_valid": False,
        "fluid_total_score_reason": None,
        "fluid_spatial_score": None,
        "fluid_temporal_score": None,
        "fluid_score_gt_visible_frame_count": int(gt_visible_frame_count),
        "fluid_score_gt_change_transition_count": int(gt_change_transition_count),
        "fluid_score_full_reference_coverage": bool(full_reference_coverage),
    }
    if fluid_kind != "liquid":
        reason = "smoke_total_not_supported" if fluid_kind == "smoke" else "liquid_type_not_declared"
    elif not full_reference_coverage:
        reason = "incomplete_gt_rollout"
    elif gt_visible_frame_count <= 0:
        reason = "no_visible_gt_rollout"
    elif gt_change_transition_count <= 0:
        reason = "no_gt_support_change"
    else:
        reason = None
    if reason:
        result["fluid_total_score_reason"] = reason
        return result

    def skill_mean(keys):
        values = [summary.get(key) for key in keys]
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1
            for value in values
        ):
            raise ValueError("Missing, non-finite or out-of-range score input")
        return float(np.mean(values))

    try:
        spatial = float(np.mean([
            skill_mean(keys)
            for keys in FLUID_TOTAL_SCORE_PROTOCOL["spatial_families"].values()
        ]))
        temporal = skill_mean(FLUID_TOTAL_SCORE_PROTOCOL["temporal_metrics"])
    except ValueError:
        result["fluid_total_score_reason"] = "invalid_required_metric"
        return result
    result.update({
        "fluid_spatial_score": spatial,
        "fluid_temporal_score": temporal,
        "fluid_total_score": float(100.0 * np.sqrt(spatial * temporal)),
        "fluid_total_score_valid": True,
        "fluid_total_score_reason": "ok",
    })
    return result


def aggregate_fluid_total_scores(objects: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Average object totals, never recombine averaged categories or skip invalids."""
    valid_count = sum(obj.get("fluid_total_score_valid") is True for obj in objects)
    valid = bool(objects) and valid_count == len(objects)
    result = {
        "fluid_total_score_valid": valid,
        "fluid_total_score_valid_object_count": valid_count,
        "fluid_total_score_object_count": len(objects),
        "fluid_total_score_reason": "ok" if valid else "invalid_object_total",
    }
    if not valid and objects:
        reasons = {obj["fluid_total_score_reason"] for obj in objects if not obj["fluid_total_score_valid"]}
        if len(reasons) == 1:
            result["fluid_total_score_reason"] = reasons.pop()
    for key in ("fluid_total_score", "fluid_spatial_score", "fluid_temporal_score"):
        result[key] = float(np.mean([obj[key] for obj in objects])) if valid else None
    return result

# Names encode each scale as a fraction of GT image height.  The effective
# integer distance/window is recorded in every object summary.
BOUNDARY_IOU_TOLERANCES_H = (
    ("d005h", 0.005),
    ("d010h", 0.010),
)
OCCUPANCY_FSS_SCALES_H = (
    ("s02h", 0.02),
    ("s10h", 0.10),
)


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size:
        raise ValueError(f"Expected a nonempty 2D mask, got shape {mask.shape}")
    return mask.astype(bool)


def _finite_mean(values: Sequence[float]) -> float:
    return nanmean(list(values))


def _finite_extreme(values: Sequence[float], mode: str) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if not finite.size:
        return float("nan")
    return float(np.min(finite) if mode == "min" else np.max(finite))


def _relative_distance_px(height: int, ratio: float) -> int:
    """Convert an image-height fraction to a positive integer distance."""
    return max(1, int(round(height * ratio)))


def _relative_odd_window_px(height: int, ratio: float) -> int:
    """Convert an image-height fraction to an odd local-window size."""
    size = max(1, int(round(height * ratio)))
    return size if size % 2 == 1 else size + 1


def _inner_boundary_band(mask: np.ndarray, distance_px: int) -> np.ndarray:
    """Return a morphology-defined inner boundary band of fixed width."""
    binary = _as_bool_mask(mask)
    if not np.any(binary):
        return np.zeros_like(binary)
    eroded = cv2.erode(
        binary.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=distance_px,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return binary & ~eroded


def _boundary_band_iou(pred_band: np.ndarray, gt_band: np.ndarray) -> float:
    union = int(np.count_nonzero(pred_band | gt_band))
    if union == 0:
        return float("nan")
    intersection = int(np.count_nonzero(pred_band & gt_band))
    return float(intersection / union)


def boundary_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    distance_px: int,
) -> float:
    """IoU of prediction and GT inner-boundary bands at a fixed tolerance."""
    if distance_px < 1:
        raise ValueError("Boundary IoU distance_px must be at least 1")
    pred_band = _inner_boundary_band(pred_mask, distance_px)
    gt_band = _inner_boundary_band(gt_mask, distance_px)
    if pred_band.shape != gt_band.shape:
        raise ValueError("Boundary IoU masks must have matching shapes")
    return _boundary_band_iou(pred_band, gt_band)


def _local_fraction(mask: np.ndarray, window_px: int) -> np.ndarray:
    """Compute local foreground fraction with zero-occupancy image padding."""
    binary = _as_bool_mask(mask).astype(np.float32)
    return cv2.boxFilter(
        binary,
        cv2.CV_32F,
        (window_px, window_px),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )


def occupancy_fss(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    window_px: int,
) -> float:
    """Fractions Skill Score for local visible-fluid occupancy."""
    if window_px < 1 or window_px % 2 == 0:
        raise ValueError("Occupancy FSS window_px must be a positive odd integer")
    pred_binary = _as_bool_mask(pred_mask)
    gt_binary = _as_bool_mask(gt_mask)
    if pred_binary.shape != gt_binary.shape:
        raise ValueError(
            "Occupancy FSS masks must have matching shapes, got "
            f"pred={pred_binary.shape}, gt={gt_binary.shape}"
        )
    pred_has_event = bool(np.any(pred_binary))
    gt_has_event = bool(np.any(gt_binary))
    if not pred_has_event and not gt_has_event:
        return float("nan")
    if not pred_has_event or not gt_has_event:
        return 0.0
    pred_fraction = _local_fraction(pred_binary, window_px)
    gt_fraction = _local_fraction(gt_binary, window_px)
    # cv2.norm accumulates without materializing full-size difference/square
    # arrays, which keeps multiscale 1080p evaluation memory-bounded.
    numerator = float(
        cv2.norm(pred_fraction, gt_fraction, normType=cv2.NORM_L2SQR)
    )
    denominator = float(
        cv2.norm(pred_fraction, normType=cv2.NORM_L2SQR)
        + cv2.norm(gt_fraction, normType=cv2.NORM_L2SQR)
    )
    if denominator == 0.0:
        return float("nan")
    # Round-off can produce tiny excursions outside the theoretical range.
    return float(np.clip(1.0 - numerator / denominator, 0.0, 1.0))


def _component_statistics(mask: np.ndarray, min_area_px: int) -> Tuple[int, float]:
    """Return valid component count and largest/total valid-component area."""
    binary = _as_bool_mask(mask).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return 0, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    valid_areas = areas[areas >= min_area_px]
    if not valid_areas.size:
        return 0, 0.0
    return int(valid_areas.size), float(np.max(valid_areas) / np.sum(valid_areas))


def _area_curve_stats(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    if not rows:
        return {
            "projected_area_curve_mae": float("nan"),
            "peak_area_error": float("nan"),
            "final_area_error": float("nan"),
            "pred_peak_area": float("nan"),
            "gt_peak_area": float("nan"),
        }

    pred = np.asarray([row["pred_projected_area"] for row in rows], dtype=np.float64)
    gt = np.asarray([row["gt_projected_area"] for row in rows], dtype=np.float64)
    pred_peak_pos = int(np.argmax(pred))
    gt_peak_pos = int(np.argmax(gt))
    pred_peak = float(pred[pred_peak_pos])
    gt_peak = float(gt[gt_peak_pos])
    return {
        "projected_area_curve_mae": float(np.mean(np.abs(pred - gt))),
        "peak_area_error": abs(pred_peak - gt_peak),
        "final_area_error": abs(float(pred[-1]) - float(gt[-1])),
        "pred_peak_area": pred_peak,
        "gt_peak_area": gt_peak,
    }


def _multiscale_frame_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    boundary_tolerances_px: Dict[str, int],
    occupancy_windows_px: Dict[str, int],
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for suffix, distance_px in boundary_tolerances_px.items():
        metrics[f"boundary_iou_{suffix}"] = boundary_iou(
            pred_mask,
            gt_mask,
            distance_px,
        )
    for suffix, window_px in occupancy_windows_px.items():
        metrics[f"occupancy_fss_{suffix}"] = occupancy_fss(
            pred_mask,
            gt_mask,
            window_px,
        )
    return metrics


def _temporal_change_metrics(
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    frame_idx: int,
    anchor_idx: int | None,
    occupancy_windows_px: Dict[str, int],
    key_suffix: str = "",
    valid_masks: Sequence[np.ndarray] | None = None,
) -> Dict[str, float]:
    """FSS of the support change since ``anchor_idx``; N/A without an anchor."""
    if anchor_idx is None:
        return {
            f"temporal_change_fss_{suffix}{key_suffix}": float("nan")
            for suffix in occupancy_windows_px
        }
    pred_change = pred_masks[frame_idx] ^ pred_masks[anchor_idx]
    gt_change = gt_masks[frame_idx] ^ gt_masks[anchor_idx]
    if valid_masks is not None:
        common_visible = valid_masks[frame_idx] & valid_masks[anchor_idx]
        pred_change &= common_visible
        gt_change &= common_visible
    return {
        f"temporal_change_fss_{suffix}{key_suffix}": occupancy_fss(
            pred_change, gt_change, window_px,
        )
        for suffix, window_px in occupancy_windows_px.items()
    }


def observation_anchors(
    count: int, pred_observation_indices: Sequence[int] | None,
) -> Tuple[List[bool], List[int | None]]:
    """New-observation flags and matched-interval anchors for temporal change.

    ``pred_observation_indices[t]`` is the prediction frame nearest-aligned to
    reference frame ``t``.  Frame ``t`` is a new observation when that index
    differs from the previous frame's; its anchor is the previous new-observation
    frame, so change is compared over equal physical intervals on both sides.  A
    frame that repeats the prediction is not a transition (N/A), not a zero.
    Without indices every frame is new and the anchor is the previous frame.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if pred_observation_indices is None:
        new_observation = [True] * count
    else:
        if any(not isinstance(value, (int, np.integer)) for value in pred_observation_indices):
            raise ValueError("pred_observation_indices must be integers")
        indices = [int(value) for value in pred_observation_indices]
        if len(indices) != count:
            raise ValueError("pred_observation_indices must have one entry per frame")
        if any(later < earlier for earlier, later in zip(indices, indices[1:])):
            raise ValueError("pred_observation_indices must be non-decreasing")
        new_observation = [True] + [later != earlier for earlier, later in zip(indices, indices[1:])]
    anchors: List[int | None] = []
    last: int | None = None
    for frame_idx, is_new in enumerate(new_observation):
        anchors.append(last if (is_new and frame_idx > 0) else None)
        if is_new:
            last = frame_idx
    return new_observation, anchors


def _multiscale_summary(
    rows: Sequence[Dict[str, Any]],
    rollout_rows: Sequence[Dict[str, Any]],
    boundary_tolerances_px: Dict[str, int],
    occupancy_windows_px: Dict[str, int],
) -> Dict[str, Any]:
    transition_rows = [row for row in rollout_rows if row["frame_idx"] > 0]
    first_temporal_key = (
        f"temporal_change_fss_{OCCUPANCY_FSS_SCALES_H[0][0]}"
    )
    repeated_observation_count = sum(
        not row["pred_new_observation"] for row in transition_rows
    )
    evaluable_transition_count = sum(
        np.isfinite(row[first_temporal_key]) for row in transition_rows
    )
    observed_rows = [row for row in transition_rows if row["pred_new_observation"]]
    summary: Dict[str, Any] = {
        "temporal_change_transition_count": len(transition_rows),
        "temporal_change_repeated_observation_count": int(repeated_observation_count),
        "temporal_change_evaluable_transition_count": int(
            evaluable_transition_count
        ),
        "temporal_change_no_event_transition_count": int(
            len(transition_rows) - repeated_observation_count - evaluable_transition_count
        ),
    }
    for suffix, distance_px in boundary_tolerances_px.items():
        key = f"boundary_iou_{suffix}"
        values = [row[key] for row in rollout_rows]
        summary.update({
            f"{key}_tolerance_px": distance_px,
            f"{key}_rollout_mean": _finite_mean(values),
            f"{key}_rollout_min": _finite_extreme(values, "min"),
            f"{key}_final": rows[-1][key],
        })
    for suffix, window_px in occupancy_windows_px.items():
        key = f"occupancy_fss_{suffix}"
        values = [row[key] for row in rollout_rows]
        summary.update({
            f"{key}_window_px": window_px,
            f"{key}_rollout_mean": _finite_mean(values),
            f"{key}_rollout_min": _finite_extreme(values, "min"),
            f"{key}_final": rows[-1][key],
        })
    for suffix, window_px in occupancy_windows_px.items():
        key = f"temporal_change_fss_{suffix}"
        values = [row[key] for row in transition_rows]
        summary.update({
            f"{key}_window_px": window_px,
            f"{key}_rollout_mean": _finite_mean(values),
            f"{key}_rollout_min": _finite_extreme(values, "min"),
            f"{key}_final": observed_rows[-1][key] if observed_rows else float("nan"),
            f"{key}_reference_clock_rollout_mean": _finite_mean(
                [row[f"{key}_reference_clock"] for row in transition_rows]
            ),
        })
    return summary


def compute_fluid_sequence_metrics(
    pred_masks: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    fps: float,
    rollout_start_frame: int = 1,
    presence_area_ratio: float = 0.0001,
    presence_area_px: int = 4,
    min_component_area_ratio: float = 0.001,
    min_component_area_px: int = 4,
    metric_mode: str = "fullmetric",
    pred_observation_indices: Sequence[int] | None = None,
    temporal_valid_masks: Sequence[np.ndarray] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute image-space fluid metrics with matched-observation temporal FSS.

    ``pred_observation_indices`` gives, per reference frame, the nearest-aligned
    prediction frame index.  Temporal change is then evaluated only at frames
    where a new prediction frame appears, over the interval since the previous
    such frame (``observation_anchors``); the per-reference-frame value is kept
    as ``temporal_change_fss_*_reference_clock``.  Without indices both agree.
    Optional ``temporal_valid_masks`` restrict changes to pixels observable at
    both interval endpoints. Spatial inputs must already have their exclusions
    applied. Omitting this argument preserves the ordinary fluid protocol.
    """
    if len(pred_masks) != len(gt_masks):
        raise ValueError(
            f"Mask sequence lengths differ: pred={len(pred_masks)}, gt={len(gt_masks)}"
        )
    if not gt_masks:
        raise ValueError("Mask sequences must contain at least one frame")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if not isinstance(rollout_start_frame, (int, np.integer)) or not 0 <= rollout_start_frame < len(gt_masks):
        raise ValueError("rollout_start_frame must leave at least one evaluated frame")
    if any(not np.isfinite(value) or value < 0 for value in (presence_area_ratio, min_component_area_ratio)):
        raise ValueError("Area ratios must be finite and non-negative")
    if any(not isinstance(value, (int, np.integer)) or value < 1 for value in (presence_area_px, min_component_area_px)):
        raise ValueError("Pixel-area thresholds must be positive integers")
    if metric_mode not in FLUID_METRIC_MODES:
        raise ValueError(
            f"Unknown fluid metric mode {metric_mode!r}; "
            f"expected one of {FLUID_METRIC_MODES}"
        )

    gt_masks = [_as_bool_mask(mask) for mask in gt_masks]
    pred_masks = [_as_bool_mask(mask) for mask in pred_masks]
    shape = gt_masks[0].shape
    if any(mask.shape != shape for mask in [*gt_masks, *pred_masks]):
        raise ValueError("All masks must share one image shape")
    if temporal_valid_masks is not None:
        temporal_valid_masks = [_as_bool_mask(mask) for mask in temporal_valid_masks]
        if len(temporal_valid_masks) != len(gt_masks) or any(mask.shape != shape for mask in temporal_valid_masks):
            raise ValueError("temporal_valid_masks must have one matching mask per frame")
    height, width = shape
    boundary_tolerances_px = {
        suffix: _relative_distance_px(height, ratio)
        for suffix, ratio in BOUNDARY_IOU_TOLERANCES_H
    }
    occupancy_windows_px = {
        suffix: _relative_odd_window_px(height, ratio)
        for suffix, ratio in OCCUPANCY_FSS_SCALES_H
    }
    new_observation, anchors = observation_anchors(len(gt_masks), pred_observation_indices)

    def temporal_fields(frame_idx: int) -> Dict[str, Any]:
        matched = _temporal_change_metrics(
            pred_masks, gt_masks, frame_idx, anchors[frame_idx], occupancy_windows_px,
            valid_masks=temporal_valid_masks,
        )
        reference_anchor = frame_idx - 1 if frame_idx > 0 else None
        if anchors[frame_idx] == reference_anchor:
            reference_clock = {f"{key}_reference_clock": value for key, value in matched.items()}
        else:
            reference_clock = _temporal_change_metrics(
                pred_masks, gt_masks, frame_idx, reference_anchor,
                occupancy_windows_px, key_suffix="_reference_clock",
                valid_masks=temporal_valid_masks,
            )
        return {
            "pred_new_observation": bool(new_observation[frame_idx]),
            "temporal_change_anchor_frame": anchors[frame_idx],
            **matched,
            **reference_clock,
        }

    rows: List[Dict[str, Any]] = []
    if metric_mode == "minimal":
        for frame_idx, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
            rows.append({
                "frame_idx": frame_idx,
                "time_sec": frame_idx / fps,
                "raw_iou": mask_iou(pred_mask, gt_mask),
                **boundary_distance_metrics(pred_mask, gt_mask, height, width),
                **_multiscale_frame_metrics(
                    pred_mask,
                    gt_mask,
                    boundary_tolerances_px,
                    occupancy_windows_px,
                ),
                **temporal_fields(frame_idx),
            })
        start = int(rollout_start_frame)
        rollout_rows = rows[start:]
        summary = {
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
            "boundary_hd95_h_rollout_max": _finite_extreme(
                [row["boundary_hd95_h"] for row in rollout_rows], "max"
            ),
        }
        summary.update(_multiscale_summary(
            rows,
            rollout_rows,
            boundary_tolerances_px,
            occupancy_windows_px,
        ))
        return rows, summary

    image_area = height * width
    gt_areas = [int(np.count_nonzero(mask)) for mask in gt_masks]
    reference_gt_area = max(gt_areas)
    presence_threshold = max(
        int(presence_area_px),
        int(round(image_area * float(presence_area_ratio))),
    )
    component_threshold = max(
        int(min_component_area_px),
        int(round(reference_gt_area * float(min_component_area_ratio))),
    )

    for frame_idx, (pred_mask, gt_mask) in enumerate(zip(pred_masks, gt_masks)):
        pred_area_px = int(np.count_nonzero(pred_mask))
        gt_area_px = int(np.count_nonzero(gt_mask))
        pred_present = pred_area_px >= presence_threshold
        gt_present = gt_area_px >= presence_threshold
        pred_center = mask_centroid(pred_mask)
        gt_center = mask_centroid(gt_mask)
        if pred_center is None and gt_center is None:
            centroid_px = float("nan")
        elif pred_center is None or gt_center is None:
            centroid_px = fallback_penalty(height, width) * height
        else:
            centroid_px = float(np.linalg.norm(pred_center - gt_center))

        pred_components, pred_largest_ratio = _component_statistics(
            pred_mask, component_threshold
        )
        gt_components, gt_largest_ratio = _component_statistics(
            gt_mask, component_threshold
        )
        largest_ratio_error = abs(pred_largest_ratio - gt_largest_ratio)
        component_mismatch = pred_components != gt_components
        pred_area = pred_area_px / image_area
        gt_area = gt_area_px / image_area

        row = {
            "frame_idx": frame_idx,
            "time_sec": frame_idx / fps,
            "pred_present": pred_present,
            "gt_present": gt_present,
            "raw_iou": mask_iou(pred_mask, gt_mask),
            **boundary_distance_metrics(pred_mask, gt_mask, height, width),
            "centroid_distance_px": centroid_px,
            "centroid_distance_h": centroid_px / height,
            "pred_projected_area": pred_area,
            "gt_projected_area": gt_area,
            "projected_area_abs_error": abs(pred_area - gt_area),
            "pred_component_count": pred_components,
            "gt_component_count": gt_components,
            "component_count_error": abs(pred_components - gt_components),
            "component_exact_match": not component_mismatch,
            "pred_largest_component_ratio": pred_largest_ratio,
            "gt_largest_component_ratio": gt_largest_ratio,
            "largest_component_ratio_abs_error": largest_ratio_error,
            "object_missing": gt_present and not pred_present,
            "object_false_positive": pred_present and not gt_present,
            **_multiscale_frame_metrics(
                pred_mask,
                gt_mask,
                boundary_tolerances_px,
                occupancy_windows_px,
            ),
            **temporal_fields(frame_idx),
        }
        rows.append(row)

    start = int(rollout_start_frame)
    rollout_rows = rows[start:]
    gt_present_rows = [row for row in rollout_rows if row["gt_present"]]
    gt_absent_rows = [row for row in rollout_rows if not row["gt_present"]]

    summary: Dict[str, Any] = {
        "num_frames": len(rows),
        "rollout_start_frame": start,
        "evaluated_rollout_frames": len(rollout_rows),
        "presence_area_threshold_px": presence_threshold,
        "component_min_area_px": component_threshold,
        "raw_iou_rollout_mean": _finite_mean(
            [row["raw_iou"] for row in rollout_rows]
        ),
        "raw_iou_rollout_min": _finite_extreme(
            [row["raw_iou"] for row in rollout_rows], "min"
        ),
        "raw_iou_final": rows[-1]["raw_iou"],
        "boundary_chamfer_h_rollout_mean": _finite_mean(
            [row["boundary_chamfer_h"] for row in rollout_rows]
        ),
        "boundary_hd95_h_rollout_mean": _finite_mean(
            [row["boundary_hd95_h"] for row in rollout_rows]
        ),
        "boundary_hd95_h_rollout_max": _finite_extreme(
            [row["boundary_hd95_h"] for row in rollout_rows], "max"
        ),
        "boundary_hd95_h_final": rows[-1]["boundary_hd95_h"],
        "centroid_trajectory_error_h_mean": _finite_mean(
            [row["centroid_distance_h"] for row in rollout_rows]
        ),
        "centroid_trajectory_error_h_max": _finite_extreme(
            [row["centroid_distance_h"] for row in rollout_rows], "max"
        ),
        "centroid_trajectory_error_h_final": rows[-1]["centroid_distance_h"],
        "component_count_mae": _finite_mean(
            [row["component_count_error"] for row in rollout_rows]
        ),
        "component_exact_match_rate": _finite_mean(
            [float(row["component_exact_match"]) for row in rollout_rows]
        ),
        "largest_component_ratio_error": _finite_mean(
            [row["largest_component_ratio_abs_error"] for row in rollout_rows]
        ),
        "object_missing_rate": (
            float(sum(row["object_missing"] for row in gt_present_rows) / len(gt_present_rows))
            if gt_present_rows else float("nan")
        ),
        "object_false_positive_rate": (
            float(
                sum(row["object_false_positive"] for row in gt_absent_rows)
                / len(gt_absent_rows)
            )
            if gt_absent_rows else float("nan")
        ),
        "gt_present_frame_count": len(gt_present_rows),
        "gt_absent_frame_count": len(gt_absent_rows),
    }
    summary.update(_multiscale_summary(
        rows,
        rollout_rows,
        boundary_tolerances_px,
        occupancy_windows_px,
    ))
    summary.update(_area_curve_stats(rollout_rows))
    return rows, summary
