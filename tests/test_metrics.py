import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frame_align import (
    align_numeric_sequence_linear,
    align_tracks_linear,
    evaluated_frame_count,
    nearest_source_indices,
)
from evaluate_dataset import _csv_scalar_summary
from io_utils import load_json, save_json
from metrics_depth import (
    _depth_cache_metadata,
    _load_cached_depths,
    _save_depth_cache,
    affine_align_depth_sequence,
    relative_disparities_to_depths,
    rigidbench_si_mse_sequence,
    si_mse,
)
from metrics_mask import chamfer_distance, centroid_distance, mask_iou
from metrics_point import compute_ate, sample_mask_points
from metrics_rigid import compute_rigid_mask_metrics, rigid_total_score
from metrics_softbody import (
    boundary_points,
    aggregate_softbody_total_scores,
    boundary_f_measure,
    boundary_chamfer_distance,
    boundary_hd95,
    component_count,
    compute_softbody_sequence_metrics,
    match_annotated_events,
    softbody_total_score,
)


def test_iou_complete_overlap():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:5, 2:5] = True
    assert mask_iou(mask, mask) == 1.0


def test_batch_csv_summary_excludes_nested_values():
    summary = {
        "name": "sample",
        "score": 1.0,
        "valid": True,
        "objects": [{"obj_id": 1}],
        "protocol": {"name": "nested"},
        "metrics": ["mask", "ate"],
    }
    assert _csv_scalar_summary(summary) == {
        "name": "sample",
        "score": 1.0,
        "valid": True,
    }


def test_save_json_serializes_nonfinite_metrics_as_null(tmp_path):
    path = tmp_path / "summary.json"
    save_json(path, {
        "score": float("nan"),
        "nested": [np.float32("inf"), np.float64(1.5)],
    })
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    assert load_json(path) == {"score": None, "nested": [None, 1.5]}


def test_iou_partial_overlap():
    a = np.zeros((8, 8), dtype=bool)
    b = np.zeros((8, 8), dtype=bool)
    a[0:2, 0:2] = True
    b[1:3, 1:3] = True
    assert mask_iou(a, b) == 1 / 7


def test_empty_masks_are_nan():
    a = np.zeros((8, 8), dtype=bool)
    assert math.isnan(mask_iou(a, a))
    assert math.isnan(centroid_distance(a, a, 8, 8))
    assert math.isnan(chamfer_distance(a, a, 8, 8))


def test_missing_mask_uses_penalty():
    gt = np.zeros((8, 8), dtype=bool)
    pred = np.zeros((8, 8), dtype=bool)
    gt[2:4, 2:4] = True
    penalty = math.sqrt(8 * 8 + 8 * 8) / 8
    assert mask_iou(pred, gt) == 0.0
    assert centroid_distance(pred, gt, 8, 8) == penalty
    assert chamfer_distance(pred, gt, 8, 8) == penalty


def test_centroid_distance_known_shift():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[2, 2] = True
    b[2, 7] = True
    assert centroid_distance(a, b, 10, 10) == 0.5


def test_chamfer_distance_known_shift():
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[2, 2] = True
    b[2, 7] = True
    assert chamfer_distance(a, b, 10, 10) == 1.0


def test_rigid_mask_metrics_match_official_empty_semantics():
    empty = np.zeros((8, 8), dtype=bool)
    visible = empty.copy()
    visible[2:4, 2:4] = True

    both_empty = compute_rigid_mask_metrics(empty, empty, 8, 8)
    assert both_empty["iou"] == 1.0
    assert math.isnan(both_empty["dist"])
    assert math.isnan(both_empty["chamfer"])

    missing_prediction = compute_rigid_mask_metrics(empty, visible, 8, 8)
    assert missing_prediction["iou"] == 0.0
    assert math.isnan(missing_prediction["dist"])
    assert math.isnan(missing_prediction["chamfer"])


def test_rigid_point_sampling_is_unique_and_uses_three_pixel_erosion():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:18, 2:18] = True
    points = sample_mask_points(mask, 20, seed=42)
    assert points.shape == (20, 2)
    assert len(np.unique(points, axis=0)) == 20
    assert np.all(points[:, 0] >= 5)
    assert np.all(points[:, 0] <= 14)
    assert np.all(points[:, 1] >= 5)
    assert np.all(points[:, 1] <= 14)


def test_rigid_ate_averages_only_jointly_visible_point_frames():
    gt = np.zeros((1, 3, 2), dtype=np.float32)
    pred = np.array([[[0.0, 0.0], [10.0, 0.0], [100.0, 0.0]]], dtype=np.float32)
    visibility = np.array([[True, True, False]])
    assert compute_ate(gt, pred, height=10, width=10, visibility=visibility) == 0.5


def test_rigid_total_score_perfect_is_100():
    scores = rigid_total_score({
        "iou_rollout_mean": 1.0,
        "chamfer_h_rollout_mean": 0.0,
        "centroid_l2_h_rollout_mean": 0.0,
        "ate_h_rollout_mean": 0.0,
        "mask_pair_coverage_rollout": 1.0,
        "ate_visibility_coverage_rollout": 1.0,
    })
    assert scores["rigid_total_score_valid"]
    assert scores["rigid_total_score"] == 100.0


def test_rigid_total_score_half_skill_calibration():
    scores = rigid_total_score({
        "iou_rollout_mean": 0.5,
        "chamfer_h_rollout_mean": 0.20,
        "centroid_l2_h_rollout_mean": 0.10,
        "ate_h_rollout_mean": 0.10,
        "mask_pair_coverage_rollout": 1.0,
        "ate_visibility_coverage_rollout": 1.0,
    })
    assert scores["rigid_iou_score"] == 0.5
    assert math.isclose(scores["rigid_chamfer_score"], 0.5)
    assert math.isclose(scores["rigid_centroid_trajectory_score"], 0.5)
    assert math.isclose(scores["rigid_point_trajectory_score"], 0.5)
    assert math.isclose(scores["rigid_total_score"], 50.0)


def test_rigid_total_score_is_unavailable_when_a_required_metric_is_missing():
    scores = rigid_total_score({
        "iou_rollout_mean": 1.0,
        "chamfer_h_rollout_mean": 0.0,
        "centroid_l2_h_rollout_mean": 0.0,
        "ate_h_rollout_mean": float("nan"),
        "mask_pair_coverage_rollout": 1.0,
        "ate_visibility_coverage_rollout": 1.0,
    })
    assert not scores["rigid_total_score_valid"]
    assert math.isnan(scores["rigid_total_score"])
    assert math.isnan(scores["rigid_point_trajectory_score"])
    assert math.isnan(scores["rigid_motion_score"])


def test_rigid_total_score_penalizes_omitted_distance_pairs_with_coverage():
    scores = rigid_total_score({
        "iou_rollout_mean": 0.1,
        "chamfer_h_rollout_mean": 0.0,
        "centroid_l2_h_rollout_mean": 0.0,
        "ate_h_rollout_mean": 0.0,
        "mask_pair_coverage_rollout": 0.1,
        "ate_visibility_coverage_rollout": 0.1,
    })
    assert scores["rigid_total_score_valid"]
    assert math.isclose(scores["rigid_total_score"], 10.0)
    assert math.isclose(scores["rigid_chamfer_conditional_score"], 1.0)
    assert math.isclose(scores["rigid_chamfer_score"], 0.1)


def test_rigid_total_score_treats_total_disappearance_as_zero_skill():
    scores = rigid_total_score({
        "iou_rollout_mean": 0.0,
        "chamfer_h_rollout_mean": float("nan"),
        "centroid_l2_h_rollout_mean": float("nan"),
        "ate_h_rollout_mean": float("nan"),
        "mask_pair_coverage_rollout": 0.0,
        "ate_visibility_coverage_rollout": 0.0,
    })
    assert scores["rigid_total_score_valid"]
    assert scores["rigid_total_score"] == 0.0
    assert math.isnan(scores["rigid_chamfer_conditional_score"])
    assert scores["rigid_chamfer_score"] == 0.0
    assert scores["rigid_point_trajectory_score"] == 0.0


def test_si_mse_scale_invariant():
    gt = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    pred = gt * 3.0
    assert abs(si_mse(pred, gt)) < 1e-10


def test_relative_vda_disparity_is_converted_to_depth():
    gt = np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float32)
    disparity = 1.0 / gt
    converted = relative_disparities_to_depths([disparity])[0]
    assert np.allclose(converted, gt)
    assert si_mse(converted, gt) == 0.0


def test_relative_vda_invalid_disparity_stays_invalid():
    disparity = np.array([[0.0, -1.0], [np.nan, np.inf]], dtype=np.float32)
    converted = relative_disparities_to_depths([disparity])[0]
    assert np.array_equal(converted, np.zeros_like(disparity))


def test_si_mse_excludes_renderer_background_sentinel_by_default():
    gt = np.array([[1.0, 2.0, 1.1212398592e10]], dtype=np.float64)
    pred = np.array([[3.0, 6.0, 1.0]], dtype=np.float64)
    assert si_mse(pred, gt) < 1e-12
    assert si_mse(pred, gt, max_valid_depth=None) > 1.0


def test_rigidbench_si_mse_sequence_rejects_different_lengths():
    depth = np.ones((2, 2), dtype=np.float32)
    try:
        rigidbench_si_mse_sequence([depth], [depth, depth])
    except ValueError as exc:
        assert "lengths differ" in str(exc)
    else:
        raise AssertionError("Expected mismatched depth sequence lengths to fail.")


def test_rigidbench_depth_affine_alignment_recovers_disparity_scale_and_shift():
    gt = np.array([[2.0, 2.5], [4.0, 5.0]], dtype=np.float32)
    gt_disparity = 1.0 / gt
    expected_scale = 2.0
    expected_shift = 0.05
    pred_disparity = (gt_disparity - expected_shift) / expected_scale
    pred = 1.0 / pred_disparity

    aligned, scale, shift = affine_align_depth_sequence([pred], [gt])
    assert np.allclose(aligned[0], gt, atol=1e-5)
    assert math.isclose(scale, expected_scale, rel_tol=1e-5)
    assert math.isclose(shift, expected_shift, rel_tol=1e-5)

    score, frame_scores, _, _ = rigidbench_si_mse_sequence([pred], [gt])
    assert score < 1e-12
    assert frame_scores[0] < 1e-12


def test_depth_cache_requires_matching_fingerprint(tmp_path):
    output_dir = tmp_path / "cache"
    output_dir.mkdir()
    frame = tmp_path / "000000.png"
    checkpoint = tmp_path / "model.pth"
    frame.write_bytes(b"frame-a")
    checkpoint.write_bytes(b"checkpoint")

    def metadata(metric=False):
        return _depth_cache_metadata(
            [frame],
            checkpoint,
            video_depth_anything_dir=None,
            encoder="vits",
            metric=metric,
            input_size=392,
            max_res=704,
            fp32=False,
            device="cuda",
        )

    expected = metadata()
    depth = np.full((2, 2), 3.0, dtype=np.float32)
    assert _load_cached_depths(output_dir, 1, expected) is None

    _save_depth_cache(output_dir, [depth], expected)
    cached = _load_cached_depths(output_dir, 1, expected)
    assert cached is not None
    assert np.array_equal(cached[0], depth)
    assert _load_cached_depths(output_dir, 1, metadata(metric=True)) is None

    frame.write_bytes(b"frame-b")
    assert _load_cached_depths(output_dir, 1, metadata()) is None


def test_frame_alignment_16_to_24():
    assert nearest_source_indices(4, 24.0, 3, 16.0) == [0, 1, 1, 2]


def test_continuous_track_alignment_is_linear():
    tracks = np.array([[[0.0, 0.0], [10.0, 20.0]]], dtype=np.float32)
    aligned = align_tracks_linear(tracks, src_fps=2.0, dst_fps=4.0, dst_count=3)
    assert np.allclose(
        aligned,
        np.array([[[0.0, 0.0], [5.0, 10.0], [10.0, 20.0]]]),
    )


def test_continuous_depth_alignment_is_linear():
    source = [
        np.full((2, 2), 2.0, dtype=np.float32),
        np.full((2, 2), 6.0, dtype=np.float32),
    ]
    aligned = align_numeric_sequence_linear(
        source,
        src_fps=2.0,
        dst_fps=4.0,
        dst_count=3,
    )
    assert np.allclose(aligned[0], 2.0)
    assert np.allclose(aligned[1], 4.0)
    assert np.allclose(aligned[2], 6.0)


def test_evaluated_frame_count_overlap():
    assert evaluated_frame_count(49, 24.0, 33, 16.0) == 49
    assert evaluated_frame_count(49, 24.0, 16, 16.0) == 23


def test_softbody_boundary_metrics_identical_masks():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 6:14] = True
    assert boundary_chamfer_distance(mask, mask, 20, 20) == 0.0
    assert boundary_hd95(mask, mask, 20, 20) == 0.0
    assert boundary_f_measure(mask, mask, 20) == 1.0


def test_full_frame_and_touching_edge_masks_have_image_perimeter_boundaries():
    full = np.ones((8, 10), dtype=bool)
    points = boundary_points(full)
    assert len(points) == 2 * 8 + 2 * 10 - 4
    assert boundary_chamfer_distance(full, full, 8, 10) == 0
    assert boundary_hd95(full, full, 8, 10) == 0
    assert boundary_f_measure(full, full, 8) == 1
    corner = np.zeros_like(full)
    corner[:4, :5] = True
    assert len(boundary_points(corner)) == 2 * 4 + 2 * 5 - 4
    assert (0., 0.) in set(map(tuple, boundary_points(corner)))
    # Brute-force distance oracle for full-frame versus partial foreground.
    distances = np.linalg.norm(points[:, None] - boundary_points(corner)[None], axis=2)
    expected_cd = .5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean())
    expected_hd = max(np.percentile(distances.min(axis=1), 95), np.percentile(distances.min(axis=0), 95))
    assert math.isclose(boundary_chamfer_distance(full, corner, 8, 10, normalized=False), expected_cd)
    assert math.isclose(boundary_hd95(full, corner, 8, 10, normalized=False), expected_hd)


def test_softbody_boundary_metrics_known_shift():
    pred = np.zeros((10, 10), dtype=bool)
    gt = np.zeros((10, 10), dtype=bool)
    pred[2, 2] = True
    gt[2, 7] = True
    assert boundary_chamfer_distance(pred, gt, 10, 10) == 0.5
    assert boundary_hd95(pred, gt, 10, 10) == 0.5
    assert boundary_f_measure(pred, gt, 10) == 0.0


def test_softbody_boundary_f_measure_accepts_shift_within_tolerance():
    pred = np.zeros((100, 100), dtype=bool)
    gt = np.zeros((100, 100), dtype=bool)
    pred[20:50, 21:51] = True
    gt[20:50, 20:50] = True
    assert boundary_f_measure(pred, gt, 100) == 1.0


def test_softbody_components_filter_small_noise():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:8, 2:8] = True
    mask[15, 15] = True
    assert component_count(mask, min_area_px=1) == 2
    assert component_count(mask, min_area_px=4) == 1


def test_softbody_sequence_exact_match_is_perfect():
    masks = []
    for width in (4, 6, 8):
        mask = np.zeros((20, 20), dtype=bool)
        mask[6:10, 5:5 + width] = True
        masks.append(mask)
    rows, summary = compute_softbody_sequence_metrics(masks, masks, fps=10.0, include_legacy_totals=True)
    assert len(rows) == 3
    assert summary["raw_iou_rollout_mean"] == 1.0
    assert summary["boundary_chamfer_h_rollout_mean"] == 0.0
    assert summary["boundary_hd95_h_rollout_mean"] == 0.0
    assert summary["height_curve_mae"] == 0.0
    assert summary["width_curve_mae"] == 0.0
    assert summary["area_curve_mae"] == 0.0
    assert summary["component_exact_match_rate"] == 1.0
    assert summary["boundary_f1_h010_rollout_mean"] == 1.0
    assert summary["softbody_geometry_score"] == 1.0
    assert summary["softbody_dynamics_score"] == 1.0
    assert summary["softbody_integrity_score"] == 1.0
    assert summary["softbody_total_score"] == 100.0
    assert summary["softbody_total_score_valid"]


def test_softbody_total_score_penalizes_wrong_rollout():
    gt = []
    pred = []
    for _ in range(3):
        gt_mask = np.zeros((40, 40), dtype=bool)
        gt_mask[12:20, 8:16] = True
        pred_mask = np.zeros((40, 40), dtype=bool)
        pred_mask[12:20, 8:16] = True
        gt.append(gt_mask)
        pred.append(pred_mask)
    _, perfect = compute_softbody_sequence_metrics(pred, gt, fps=10.0, include_legacy_totals=True)

    shifted = [pred[0]]
    for _ in range(2):
        mask = np.zeros((40, 40), dtype=bool)
        mask[12:20, 20:28] = True
        shifted.append(mask)
    _, degraded = compute_softbody_sequence_metrics(shifted, gt, fps=10.0, include_legacy_totals=True)

    assert degraded["boundary_f1_h010_rollout_mean"] < 1.0
    assert degraded["softbody_geometry_score"] < perfect["softbody_geometry_score"]
    assert degraded["softbody_dynamics_score"] < perfect["softbody_dynamics_score"]
    assert degraded["softbody_total_score"] < perfect["softbody_total_score"]


def test_softbody_total_score_rejects_disappearing_object():
    visible = np.zeros((40, 40), dtype=bool)
    visible[12:20, 8:16] = True
    empty = np.zeros_like(visible)
    _, summary = compute_softbody_sequence_metrics(
        [visible, empty, empty],
        [visible, visible, visible],
        fps=10.0,
        include_legacy_totals=True,
    )
    assert summary["object_missing_rate"] == 1.0
    assert summary["softbody_integrity_score"] == 0.0
    assert summary["softbody_total_score"] == 0.0
    assert summary["softbody_total_score_valid"]


def test_softbody_total_score_combines_mutually_exclusive_presence_errors():
    summary = {
        "raw_iou_rollout_mean": 0.5,
        "boundary_f1_h010_rollout_mean": 0.5,
        "centroid_distance_h_rollout_mean": 0.1,
        "height_curve_mae": 0.1,
        "width_curve_mae": 0.1,
        "area_curve_mae": 0.1,
        "object_missing_rate": 0.5,
        "false_positive_rate": 0.5,
        "topology_violation_frame_rate": 0.0,
    }
    scores = softbody_total_score(summary)
    assert scores["softbody_integrity_score"] == 0.0
    assert scores["softbody_total_score"] == 0.0


def test_softbody_total_score_uses_fixed_hierarchical_formula():
    summary = {
        "raw_iou_rollout_mean": 0.8,
        "boundary_f1_h010_rollout_mean": 0.6,
        "centroid_distance_h_rollout_mean": 0.1,
        "height_curve_mae": 0.25,
        "width_curve_mae": 0.25,
        "area_curve_mae": 0.25,
        "object_missing_rate": 0.0,
        "false_positive_rate": 0.36,
        "topology_violation_frame_rate": 0.0,
    }
    scores = softbody_total_score(summary)

    assert scores["softbody_geometry_score"] == 0.7
    assert math.isclose(scores["softbody_trajectory_score"], math.exp(-1.0))
    assert math.isclose(scores["softbody_deformation_score"], math.exp(-1.0))
    assert math.isclose(scores["softbody_dynamics_score"], math.exp(-1.0))
    assert scores["softbody_integrity_score"] == 0.8
    expected = 100.0 * 0.7**0.5 * math.exp(-1.0) ** 0.35 * 0.8**0.15
    assert math.isclose(scores["softbody_total_score"], expected)


def test_softbody_total_score_is_invalid_for_missing_integrity_metric():
    summary = {
        "raw_iou_rollout_mean": 1.0,
        "boundary_f1_h010_rollout_mean": 1.0,
        "centroid_distance_h_rollout_mean": 0.0,
        "height_curve_mae": 0.0,
        "width_curve_mae": 0.0,
        "area_curve_mae": 0.0,
        "object_missing_rate": float("nan"),
        "false_positive_rate": 0.0,
        "topology_violation_frame_rate": 0.0,
    }
    scores = softbody_total_score(summary)
    assert math.isnan(scores["softbody_integrity_score"])
    assert math.isnan(scores["softbody_total_score"])
    assert not scores["softbody_total_score_valid"]


def test_softbody_topology_excludes_presence_mismatch_frames():
    visible = np.zeros((40, 40), dtype=bool)
    visible[12:20, 8:16] = True
    empty = np.zeros_like(visible)
    _, summary = compute_softbody_sequence_metrics(
        [visible, empty, visible],
        [visible, visible, visible],
        fps=10.0,
        include_legacy_totals=True,
    )
    assert summary["object_missing_rate"] == 0.5
    assert summary["component_exact_match_rate"] == 0.5
    assert summary["topology_evaluable_frame_rate"] == 0.5
    assert summary["topology_violation_frame_rate"] == 0.0
    assert math.isclose(summary["softbody_integrity_score"], math.sqrt(0.5))


def test_softbody_topology_detects_split_when_both_masks_are_visible():
    gt = np.zeros((40, 40), dtype=bool)
    gt[12:20, 8:24] = True
    split = np.zeros_like(gt)
    split[12:20, 8:14] = True
    split[12:20, 18:24] = True
    _, summary = compute_softbody_sequence_metrics(
        [gt, split],
        [gt, gt],
        fps=10.0,
        include_legacy_totals=True,
    )
    assert summary["topology_evaluable_frame_rate"] == 1.0
    assert summary["topology_violation_frame_rate"] == 1.0
    assert summary["softbody_integrity_score"] == 0.0


def test_softbody_object_macro_total_requires_every_object_to_be_valid():
    valid_rows = [
        {"softbody_total_score": 80.0, "softbody_total_score_valid": True},
        {"softbody_total_score": 40.0, "softbody_total_score_valid": True},
    ]
    aggregate = aggregate_softbody_total_scores(valid_rows)
    assert aggregate["softbody_total_score_valid"]
    assert aggregate["softbody_total_score"] == 60.0

    invalid = aggregate_softbody_total_scores([
        valid_rows[0],
        {"softbody_total_score": float("nan"), "softbody_total_score_valid": False},
    ])
    assert not invalid["softbody_total_score_valid"]
    assert math.isnan(invalid["softbody_total_score"])


def test_softbody_minimal_mode_only_returns_three_metric_families():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 6:14] = True
    rows, summary = compute_softbody_sequence_metrics(
        [mask, mask],
        [mask, mask],
        fps=10.0,
        metric_mode="minimal",
    )
    assert set(rows[0]) == {
        "frame_idx",
        "time_sec",
        "raw_iou",
        "boundary_chamfer_px",
        "boundary_chamfer_h",
        "boundary_hd95_px",
        "boundary_hd95_h",
    }
    assert set(summary) == {
        "num_frames",
        "rollout_start_frame",
        "evaluated_rollout_frames",
        "raw_iou_rollout_mean",
        "boundary_chamfer_h_rollout_mean",
        "boundary_hd95_h_rollout_mean",
    }
    assert summary["raw_iou_rollout_mean"] == 1.0
    assert summary["boundary_chamfer_h_rollout_mean"] == 0.0
    assert summary["boundary_hd95_h_rollout_mean"] == 0.0


def test_softbody_rollout_start_must_leave_an_evaluated_frame():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 6:14] = True
    for mode in ("minimal", "fullmetric"):
        try:
            compute_softbody_sequence_metrics(
                [mask, mask],
                [mask, mask],
                fps=10.0,
                rollout_start_frame=2,
                metric_mode=mode,
            )
        except ValueError as exc:
            assert "must select at least one frame" in str(exc)
        else:
            raise AssertionError("Expected an empty rollout range to fail")


def test_softbody_response_curve_and_peak_timing_error():
    base = np.zeros((20, 20), dtype=bool)
    compressed = np.zeros((20, 20), dtype=bool)
    base[6:10, 6:10] = True
    compressed[7:9, 4:12] = True
    gt = [base, compressed, compressed]
    pred = [base, base, compressed]
    _, summary = compute_softbody_sequence_metrics(pred, gt, fps=10.0)
    assert summary["height_curve_mae"] == 0.25
    assert summary["width_curve_mae"] == 0.5
    assert abs(summary["height_peak_time_error_seconds"] - 0.1) < 1e-12
    compression_event = summary["derived_event_metrics"]["events"][0]
    assert compression_event["matched"]
    assert abs(compression_event["time_error_seconds"] - 0.1) < 1e-12


def test_softbody_missing_annotated_event_uses_duration_penalty():
    result = match_annotated_events(
        [{"obj_id": 1, "name": "contact_start", "time_sec": 0.4}],
        [],
        duration_seconds=2.0,
    )
    assert result["missing_event_rate"] == 1.0
    assert result["event_time_penalized_mae_seconds"] == 2.0


def test_softbody_extra_event_rate_uses_predicted_event_count():
    result = match_annotated_events(
        [{"name": "contact", "time_sec": 0.4}],
        [
            {"name": "contact", "time_sec": 0.5},
            {"name": "release", "time_sec": 0.8},
        ],
        duration_seconds=2.0,
    )
    assert result["extra_event_count"] == 1
    assert result["pred_event_count"] == 2
    assert result["extra_event_rate"] == 0.5


def test_softbody_annotated_event_time_must_be_in_sequence():
    try:
        match_annotated_events(
            [{"name": "contact", "time_sec": 2.1}],
            [],
            duration_seconds=2.0,
        )
    except ValueError as exc:
        assert "must be within" in str(exc)
    else:
        raise AssertionError("Expected an out-of-range event time to fail")


def test_softbody_short_prediction_handles_gt_events_beyond_evaluated_interval(tmp_path):
    import json
    import cv2
    import evaluate_softbody as soft
    from io_utils import frame_name, object_mask_dir, write_mask

    gt_dir = tmp_path / "gt_soft"
    (gt_dir / "masks" / "obj_0001").mkdir(parents=True)
    (gt_dir / "metadata.json").write_text(json.dumps({
        "fps": 10, "width": 32, "height": 32, "num_frames": 6,
        "objects": [{"obj_id": 1, "name": "pad"}],
        "softbody_events": [
            {"obj_id": 1, "name": "contact", "time_sec": 0.1},
            {"obj_id": 1, "name": "rebound", "time_sec": 0.4},
        ],
    }))
    pred_masks = tmp_path / "pred_masks"
    (pred_masks / "obj_0001").mkdir(parents=True)
    pred_video = tmp_path / "short.avi"
    writer = cv2.VideoWriter(str(pred_video), cv2.VideoWriter_fourcc(*"FFV1"), 10, (32, 32))
    assert writer.isOpened()
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    for idx in range(6):
        write_mask(object_mask_dir(gt_dir / "masks", 1) / frame_name(idx), mask)
    for idx in range(3):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        write_mask(object_mask_dir(pred_masks, 1) / frame_name(idx), mask)
    writer.release()

    pred_events = tmp_path / "pred_events.json"
    pred_events.write_text(json.dumps([
        {"obj_id": 1, "name": "contact", "time_sec": 0.1},
    ]))
    summary = soft.evaluate(soft.build_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks),
        "--pred_events_json", str(pred_events),
        "--output_dir", str(tmp_path / "out_short"),
    ]))
    events = summary["annotated_event_metrics"]
    assert events["matched_event_count"] == 1
    assert events["gt_event_count"] == 1
    assert events["gt_events_outside_evaluated_interval"] == 1
    assert events["pred_events_outside_evaluated_interval"] == 0

    # Events beyond GT's own full duration (0.5s) must still fail validation.
    bad_gt_events = tmp_path / "bad_gt_events.json"
    bad_gt_events.write_text(json.dumps([{"obj_id": 1, "name": "bad", "time_sec": 0.9}]))
    try:
        soft.evaluate(soft.build_parser().parse_args([
            "--gt_sample_dir", str(gt_dir),
            "--pred_video", str(pred_video),
            "--generated_masks_dir", str(pred_masks),
            "--gt_events_json", str(bad_gt_events),
            "--output_dir", str(tmp_path / "out_bad_gt"),
        ]))
    except ValueError as exc:
        assert "must be within" in str(exc)
    else:
        raise AssertionError("Expected event past GT full duration to fail")


def test_softbody_pred_sample_events_remap_ids_and_allow_longer_mask_timeline(tmp_path):
    import json
    import cv2
    import evaluate_softbody as soft
    from io_utils import frame_name, object_mask_dir, write_mask

    gt_dir = tmp_path / "gt_remap"
    pred_dir = tmp_path / "pred_remap"
    (gt_dir / "masks" / "obj_0001").mkdir(parents=True)
    (pred_dir / "masks" / "obj_0009").mkdir(parents=True)
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    (gt_dir / "metadata.json").write_text(json.dumps({
        "fps": 1, "width": 32, "height": 32, "num_frames": 3,
        "objects": [{"obj_id": 1, "name": "cloth"}],
        "softbody_events": [{"obj_id": 1, "name": "contact", "time_sec": 1.0}],
    }))
    (pred_dir / "metadata.json").write_text(json.dumps({
        "fps": 1, "width": 32, "height": 32, "num_frames": 5,
        "render_video": "render.avi",
        "objects": [{"obj_id": 9, "name": "cloth"}],
    }))
    for idx in range(3):
        write_mask(object_mask_dir(gt_dir / "masks", 1) / frame_name(idx), mask)
    for idx in range(5):
        write_mask(object_mask_dir(pred_dir / "masks", 9) / frame_name(idx), mask)
    writer = cv2.VideoWriter(str(pred_dir / "render.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 1, (32, 32))
    assert writer.isOpened()
    for _ in range(3):  # 2s RGB video while pred_sample masks span 4s
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    pred_events = tmp_path / "pred_events_remap.json"
    pred_events.write_text(json.dumps([
        {"obj_id": 9, "name": "contact", "time_sec": 1.0},
        {"obj_id": 9, "name": "later", "time_sec": 3.0},
    ]))
    summary = soft.evaluate(soft.build_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_sample_dir", str(pred_dir),
        "--pred_events_json", str(pred_events),
        "--output_dir", str(tmp_path / "out_remap"),
    ]))
    events = summary["annotated_event_metrics"]
    assert events["matched_event_count"] == 1
    assert events["missing_event_count"] == 0
    assert events["extra_event_count"] == 0
    assert events["pred_events_outside_evaluated_interval"] == 1

    # Omitted pred event obj_id defaults to 1 and remaps to matched GT actor 7; unmatched pred actor
    # colliding with a GT ID never collides with negative GT IDs either.
    gt_neg = tmp_path / "gt_neg"
    pred_neg = tmp_path / "pred_neg"
    (gt_neg / "masks" / "obj_0007").mkdir(parents=True)
    (gt_neg / "masks" / "obj_-003").mkdir(parents=True)
    (pred_neg / "masks" / "obj_0001").mkdir(parents=True)
    (pred_neg / "masks" / "obj_-003").mkdir(parents=True)
    (gt_neg / "metadata.json").write_text(json.dumps({
        "fps": 1, "width": 32, "height": 32, "num_frames": 2,
        "objects": [{"obj_id": 7, "name": "cloth"}, {"obj_id": -3, "name": "ribbon"}],
        "softbody_events": [
            {"obj_id": 7, "name": "contact", "time_sec": 1.0},
            {"obj_id": -3, "name": "snap", "time_sec": 1.0},
        ],
    }))
    (pred_neg / "metadata.json").write_text(json.dumps({
        "fps": 1, "width": 32, "height": 32, "num_frames": 2,
        "render_video": "render.avi",
        "objects": [
            {"obj_id": 1, "name": "cloth"},
            {"obj_id": -3, "name": "ribbon"},
            {"obj_id": 7, "name": "extra_actor"},
        ],
    }))
    for idx in range(2):
        write_mask(object_mask_dir(gt_neg / "masks", 7) / frame_name(idx), mask)
        write_mask(object_mask_dir(gt_neg / "masks", -3) / frame_name(idx), mask)
        write_mask(object_mask_dir(pred_neg / "masks", 1) / frame_name(idx), mask)
        write_mask(object_mask_dir(pred_neg / "masks", -3) / frame_name(idx), mask)
    writer = cv2.VideoWriter(str(pred_neg / "render.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 1, (32, 32))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    pred_ev_neg = tmp_path / "pred_ev_neg.json"
    pred_ev_neg.write_text(json.dumps([
        {"name": "contact", "time_sec": 1.0},             # omitted obj_id -> 1 -> remapped to GT 7
        {"obj_id": 7, "name": "snap", "time_sec": 1.0},   # unmatched pred actor 7 must NOT match GT -3 or 7
    ]))
    s_neg = soft.evaluate(soft.build_parser().parse_args([
        "--gt_sample_dir", str(gt_neg),
        "--pred_sample_dir", str(pred_neg),
        "--pred_events_json", str(pred_ev_neg),
        "--output_dir", str(tmp_path / "out_neg"),
    ]))
    ev_neg = s_neg["annotated_event_metrics"]
    assert ev_neg["matched_event_count"] == 1
    assert ev_neg["missing_event_count"] == 1
    assert ev_neg["extra_event_count"] == 1
