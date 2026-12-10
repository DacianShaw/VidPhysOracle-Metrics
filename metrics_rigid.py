"""Rigid-body aggregate scores derived from image-space reference metrics."""

import math
from typing import Any, Dict

import numpy as np

from metrics_mask import chamfer_distance, centroid_distance, mask_iou


RIGID_EVALUATION_PROTOCOL = "rigidbench_2d_v2"

# Fixed protocol constants for the rigid-body Unified Physical Consistency Score.
RIGID_TOTAL_SCORE_PROTOCOL = {
    "name": "rigid_2d_total_v1",
    "required_metrics": [
        "iou_rollout_mean",
        "mask_pair_coverage_rollout",
        "ate_visibility_coverage_rollout",
    ],
    "conditionally_required_metrics": {
        "chamfer_h_rollout_mean": "mask_pair_coverage_rollout > 0",
        "centroid_l2_h_rollout_mean": "mask_pair_coverage_rollout > 0",
        "ate_h_rollout_mean": "ate_visibility_coverage_rollout > 0",
    },
    # At these errors the corresponding skill is exactly 0.5. Chamfer is the
    # sum of two directed mean distances, so 0.20H represents 0.10H per
    # direction when both directed terms are equal. Overlap can make the
    # Chamfer response to a literal translation smaller; IoU covers overlap.
    "centroid_half_skill_height_ratio": 0.10,
    "chamfer_half_skill_height_ratio": 0.20,
    "ate_half_skill_height_ratio": 0.10,
    "metric_weights": {
        "iou": 0.25,
        "chamfer": 0.25,
        "centroid_l2": 0.25,
        "ate": 0.25,
    },
    "sample_aggregation": "normalize_then_equal_weight_metrics",
}


def compute_rigid_mask_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    height: int,
    width: int,
) -> Dict[str, float]:
    """Compute rigid-body IoU, centroid L2, and foreground Chamfer distance.

    IoU is 1.0 when both masks are empty and 0.0 when one is empty. Centroid L2
    and Chamfer are NaN when either mask is empty.
    """
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Rigid mask shapes differ: pred={pred.shape}, gt={gt.shape}")
    if pred.shape != (height, width):
        raise ValueError(
            f"Rigid mask shape {pred.shape} does not match {(height, width)}"
        )

    pred_visible = bool(np.any(pred))
    gt_visible = bool(np.any(gt))
    if not pred_visible and not gt_visible:
        iou = 1.0
    else:
        iou = mask_iou(pred, gt)
    if not pred_visible or not gt_visible:
        centroid_l2 = float("nan")
        chamfer = float("nan")
    else:
        centroid_l2 = centroid_distance(pred, gt, height, width)
        chamfer = chamfer_distance(pred, gt, height, width)
    return {"iou": iou, "dist": centroid_l2, "chamfer": chamfer}


def _bounded_skill(value: Any) -> float:
    value = float(value)
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(value, 0.0, 1.0))


def _error_skill(value: Any, half_skill_error: float) -> float:
    value = float(value)
    if not np.isfinite(value) or half_skill_error <= 0.0:
        return float("nan")
    return float(math.exp(-math.log(2.0) * max(value, 0.0) / half_skill_error))


def _coverage_adjusted_error_skill(
    value: Any,
    half_skill_error: float,
    coverage: float,
) -> tuple[float, float]:
    """Return conditional and coverage-adjusted skills.

    A zero coverage is an observed total disappearance and therefore has zero
    adjusted skill even though the conditional distance is undefined. With
    positive coverage, an undefined distance remains an invalid score.
    """
    conditional = _error_skill(value, half_skill_error)
    if not np.isfinite(coverage):
        return conditional, float("nan")
    if coverage == 0.0:
        return conditional, 0.0
    if not np.isfinite(conditional):
        return conditional, float("nan")
    return conditional, conditional * coverage


def rigid_total_score(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the 0-100 rigid-body Unified Physical Consistency Score (Eq. 8).

    Equally weights rollout IoU and coverage-adjusted skills for foreground
    Chamfer, centroid L2, and point ATE. Missing required metrics invalidate
    the total rather than reweighting terms.
    """
    protocol = RIGID_TOTAL_SCORE_PROTOCOL
    iou_skill = _bounded_skill(summary.get("iou_rollout_mean", float("nan")))
    mask_coverage = _bounded_skill(
        summary.get("mask_pair_coverage_rollout", float("nan"))
    )
    track_coverage = _bounded_skill(
        summary.get("ate_visibility_coverage_rollout", float("nan"))
    )

    chamfer_conditional_skill, chamfer_skill = _coverage_adjusted_error_skill(
        summary.get("chamfer_h_rollout_mean", float("nan")),
        protocol["chamfer_half_skill_height_ratio"],
        mask_coverage,
    )
    geometry = 0.5 * (iou_skill + chamfer_skill)

    centroid_conditional_skill, centroid_skill = _coverage_adjusted_error_skill(
        summary.get("centroid_l2_h_rollout_mean", float("nan")),
        protocol["centroid_half_skill_height_ratio"],
        mask_coverage,
    )
    point_conditional_skill, point_skill = _coverage_adjusted_error_skill(
        summary.get("ate_h_rollout_mean", float("nan")),
        protocol["ate_half_skill_height_ratio"],
        track_coverage,
    )
    motion = 0.5 * (centroid_skill + point_skill)

    valid = all(
        np.isfinite(value)
        for value in [
            iou_skill,
            mask_coverage,
            track_coverage,
            chamfer_skill,
            centroid_skill,
            point_skill,
        ]
    )

    if not valid:
        total = float("nan")
    else:
        weights = protocol["metric_weights"]
        total = 100.0 * (
            weights["iou"] * iou_skill
            + weights["chamfer"] * chamfer_skill
            + weights["centroid_l2"] * centroid_skill
            + weights["ate"] * point_skill
        )

    return {
        "rigid_iou_score": iou_skill,
        "rigid_mask_pair_coverage_score": mask_coverage,
        "rigid_chamfer_conditional_score": chamfer_conditional_skill,
        "rigid_chamfer_score": chamfer_skill,
        "rigid_geometry_score": geometry,
        "rigid_centroid_trajectory_conditional_score": (
            centroid_conditional_skill
        ),
        "rigid_centroid_trajectory_score": centroid_skill,
        "rigid_ate_visibility_coverage_score": track_coverage,
        "rigid_point_trajectory_conditional_score": point_conditional_skill,
        "rigid_point_trajectory_score": point_skill,
        "rigid_motion_score": motion,
        "rigid_total_score": total,
        "rigid_total_score_valid": bool(valid),
    }
