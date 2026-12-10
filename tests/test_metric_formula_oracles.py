"""Independent numerical oracles for mask and boundary observables.

Uses exhaustive distances and explicit window sums to verify production
KD-tree and OpenCV filter implementations.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics_fluid import (
    boundary_iou,
    compute_fluid_sequence_metrics,
    compute_fluid_total_score,
    occupancy_fss,
)
from metrics_rigid import compute_rigid_mask_metrics
from metrics_softbody import (
    boundary_distance_metrics,
    boundary_f_measure,
    compute_softbody_sequence_metrics,
    softbody_total_score,
)

CASES = ["shift", "holes_and_edges", "thin", "identity", "one_empty", "both_empty", "full"]


def erode_square(mask, radius):
    padded = np.pad(mask, radius, constant_values=False)
    windows = sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1))
    return windows.all(axis=(-2, -1))


def contour(mask):
    return mask & ~erode_square(mask, 1)


def oracle_iou(pred, gt):
    union = np.count_nonzero(pred | gt)
    return np.count_nonzero(pred & gt) / union if union else float("nan")


def oracle_fss(pred, gt, window):
    if not np.any(pred) and not np.any(gt):
        return float("nan")
    fields = []
    for mask in (pred, gt):
        padded = np.pad(mask.astype(np.float64), window // 2)
        windows = sliding_window_view(padded, (window, window))
        fields.append(windows.sum(axis=(-2, -1)) / (window * window))
    p, g = fields
    return 1 - float(np.sum((p - g) ** 2) / np.sum(p * p + g * g))


def masks(case):
    pred = np.zeros((21, 29), dtype=bool)
    gt = pred.copy()
    if case == "shift":
        pred[4:12, 7:18] = True
        gt[6:14, 10:21] = True
    elif case == "holes_and_edges":
        pred[:15, :19] = True
        pred[4:9, 5:11] = False
        gt[:16, :17] = True
        gt[6:8, 6:12] = False
    elif case == "thin":
        pred[2:19, 14] = True
        gt[4:18, 15] = True
    elif case == "identity":
        pred[2:18, 3:17] = True
        gt = pred.copy()
    elif case == "one_empty":
        pred[4:12, 7:18] = True
    elif case == "both_empty":
        pass
    elif case == "full":
        pred[:] = True
        gt[:] = True
        gt[8:10, 9:15] = False
    else:
        rng = np.random.default_rng(int(case))
        pred = rng.random(pred.shape) > 0.65
        gt = rng.random(gt.shape) > 0.65
    return pred, gt


@pytest.mark.parametrize("case", CASES + ["17", "29"])
def test_rigid_and_boundary_distances_against_exhaustive_oracle(case):
    pred, gt = masks(case)
    height, width = gt.shape
    rigid = compute_rigid_mask_metrics(pred, gt, height, width)
    boundary = boundary_distance_metrics(pred, gt, height, width)
    if not np.any(pred | gt):
        assert rigid["iou"] == 1
        assert math.isnan(rigid["dist"]) and math.isnan(rigid["chamfer"])
        assert all(math.isnan(value) for value in boundary.values())
        return
    assert rigid["iou"] == pytest.approx(oracle_iou(pred, gt), abs=1e-14)
    if not np.any(pred) or not np.any(gt):
        assert math.isnan(rigid["dist"]) and math.isnan(rigid["chamfer"])
        penalty = math.hypot(width, height) / height
        assert boundary["boundary_chamfer_h"] == pytest.approx(penalty)
        assert boundary["boundary_hd95_h"] == pytest.approx(penalty)
        return
    pred_points, gt_points = np.argwhere(pred), np.argwhere(gt)
    distances = cdist(pred_points, gt_points)
    centroid = np.linalg.norm(pred_points.mean(axis=0) - gt_points.mean(axis=0)) / height
    chamfer = (distances.min(axis=0).mean() + distances.min(axis=1).mean()) / height
    assert rigid["dist"] == pytest.approx(centroid, abs=1e-14)
    assert rigid["chamfer"] == pytest.approx(chamfer, abs=1e-14)
    distances = cdist(np.argwhere(contour(pred)), np.argwhere(contour(gt)))
    left, right = distances.min(axis=0), distances.min(axis=1)
    expected_chamfer = (left.mean() + right.mean()) / 2
    expected_hd95 = max(np.quantile(left, 0.95), np.quantile(right, 0.95))
    for key, expected in [
        ("boundary_chamfer_px", expected_chamfer),
        ("boundary_hd95_px", expected_hd95),
        ("boundary_chamfer_h", expected_chamfer / height),
        ("boundary_hd95_h", expected_hd95 / height),
    ]:
        assert boundary[key] == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("radius", [1, 2, 5])
def test_boundary_iou_against_explicit_erosion(case, radius):
    pred, gt = masks(case)
    expected = oracle_iou(pred & ~erode_square(pred, radius), gt & ~erode_square(gt, radius))
    np.testing.assert_allclose(boundary_iou(pred, gt, radius), expected, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("window", [1, 5, 23])
def test_fss_against_float64_explicit_window_sums(case, window):
    pred, gt = masks(case)
    np.testing.assert_allclose(
        occupancy_fss(pred, gt, window), oracle_fss(pred, gt, window),
        rtol=0, atol=1e-7, equal_nan=True,
    )


@pytest.mark.parametrize("radius", [1, 2, 4])
def test_boundary_f1_against_pairwise_raster_ellipse_membership(radius):
    pred, gt = masks("holes_and_edges")
    height = pred.shape[0]
    pred_points, gt_points = np.argwhere(contour(pred)), np.argwhere(contour(gt))
    dy = np.abs(pred_points[:, None, 0] - gt_points[None, :, 0])
    dx = np.abs(pred_points[:, None, 1] - gt_points[None, :, 1])
    # OpenCV's declared raster ellipse rounds each row's horizontal extent.
    extent = np.rint(np.sqrt(np.maximum(0, radius * radius - dy * dy)))
    match = (dy <= radius) & (dx <= extent)
    precision, recall = match.any(axis=1).mean(), match.any(axis=0).mean()
    expected = 2 * precision * recall / (precision + recall)
    actual = boundary_f_measure(pred, gt, height, tolerance_height_ratio=radius / height)
    assert actual == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_common_integer_scaling_preserves_iou_centroid_and_soft_response_ratios(factor):
    pred, gt = masks("shift")
    height, width = pred.shape

    def upscale(mask):
        return np.repeat(np.repeat(mask, factor, axis=0), factor, axis=1)

    before = compute_rigid_mask_metrics(pred, gt, height, width)
    after = compute_rigid_mask_metrics(upscale(pred), upscale(gt), height * factor, width * factor)
    assert after["iou"] == pytest.approx(before["iou"], abs=1e-14)
    assert after["dist"] == pytest.approx(before["dist"], abs=1e-14)
    gt_sequence = [gt, np.roll(gt, 1, axis=0), gt]
    pred_sequence = [pred, pred, np.roll(pred, 1, axis=1)]
    _, before = compute_softbody_sequence_metrics(pred_sequence, gt_sequence, 24)
    _, after = compute_softbody_sequence_metrics(
        list(map(upscale, pred_sequence)), list(map(upscale, gt_sequence)), 24,
    )
    for key in ("height_curve_mae", "width_curve_mae", "area_curve_mae", "centroid_distance_h_rollout_mean"):
        assert after[key] == pytest.approx(before[key], abs=1e-14)


def test_temporal_xor_and_observation_anchors_against_manual_intervals():
    _, mask = masks("shift")
    gt = [np.roll(mask, idx, axis=1) for idx in range(4)]
    pred = [gt[0], gt[0], gt[2], gt[3]]
    rows, summary = compute_fluid_sequence_metrics(
        pred, gt, 24, pred_observation_indices=[0, 0, 1, 2],
    )
    assert math.isnan(rows[1]["temporal_change_fss_s10h"])
    # New observation at t=2 compares the same 0->2 interval on both sides.
    for frame, anchor in [(2, 0), (3, 2)]:
        assert rows[frame]["temporal_change_anchor_frame"] == anchor
        for suffix in ("s02h", "s10h"):
            window = summary[f"temporal_change_fss_{suffix}_window_px"]
            expected = oracle_fss(pred[frame] ^ pred[anchor], gt[frame] ^ gt[anchor], window)
            assert rows[frame][f"temporal_change_fss_{suffix}"] == pytest.approx(expected, abs=1e-7)
    assert summary["temporal_change_evaluable_transition_count"] == 2
    assert summary["temporal_change_repeated_observation_count"] == 1


def test_soft_event_times_and_frame_zero_normalization_have_analytic_answers():
    def box(height):
        mask = np.zeros((30, 40), dtype=bool)
        mask[5:5 + height, 10:18] = True
        return mask

    gt = list(map(box, [8, 4, 6, 8]))
    pred = list(map(box, [8, 6, 4, 8]))
    _, summary = compute_softbody_sequence_metrics(pred, gt, 24, rollout_start_frame=1)
    assert summary["height_curve_mae"] == pytest.approx(1 / 6)
    assert summary["area_curve_mae"] == pytest.approx(1 / 6)
    assert summary["width_curve_mae"] == 0
    event = next(item for item in summary["derived_event_metrics"]["events"] if item["name"] == "max_compression")
    assert event["gt_time_seconds"] == pytest.approx(1 / 24)
    assert event["pred_time_seconds"] == pytest.approx(2 / 24)
    assert event["time_error_seconds"] == pytest.approx(1 / 24)


def test_total_formulas_against_closed_form_values():
    soft = {
        "raw_iou_rollout_mean": 0.8, "boundary_f1_h010_rollout_mean": 0.9,
        "centroid_distance_h_rollout_mean": 0.03,
        "height_curve_mae": 0.1, "width_curve_mae": 0.2, "area_curve_mae": 0.3,
        "object_missing_rate": 0.1, "false_positive_rate": 0.05,
        "topology_violation_frame_rate": 0.2,
    }
    geometry = 0.85
    dynamics = math.sqrt(math.exp(-0.03 / 0.10) * math.exp(-0.2 / 0.25))
    integrity = math.sqrt(0.85 * 0.8)
    expected = 100 * geometry ** 0.5 * dynamics ** 0.35 * integrity ** 0.15
    assert softbody_total_score(soft)["softbody_total_score"] == pytest.approx(expected)
    fluid = {
        "raw_iou_rollout_mean": 0.8,
        "boundary_iou_d005h_rollout_mean": 0.6, "boundary_iou_d010h_rollout_mean": 0.7,
        "occupancy_fss_s02h_rollout_mean": 0.9, "occupancy_fss_s10h_rollout_mean": 0.95,
        "temporal_change_fss_s02h_rollout_mean": 0.5, "temporal_change_fss_s10h_rollout_mean": 0.7,
    }
    expected = 100 * math.sqrt(((0.8 + 0.65 + 0.925) / 3) * 0.6)
    actual = compute_fluid_total_score(
        fluid, fluid_kind="liquid", gt_visible_frame_count=3, gt_change_transition_count=3,
    )
    assert actual["fluid_total_score"] == pytest.approx(expected)


def test_ssim_against_independent_skimage_gaussian_population_definition():
    from skimage.metrics import structural_similarity
    from metrics_perceptual import ssim_rgb

    rng = np.random.default_rng(21)
    gt = rng.integers(0, 256, (37, 43, 3), dtype=np.uint8)
    pred = gt.copy()
    pred[10:22, 12:25] = 120
    expected = structural_similarity(
        gt.astype(float) / 255, pred.astype(float) / 255, data_range=1,
        channel_axis=2, gaussian_weights=True, sigma=1.5, win_size=11,
        use_sample_covariance=False,
    )
    assert ssim_rgb(pred, gt) == pytest.approx(expected, abs=2e-6)
