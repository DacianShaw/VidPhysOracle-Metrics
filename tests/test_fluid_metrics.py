import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics_fluid import boundary_iou, compute_fluid_sequence_metrics, occupancy_fss


@pytest.mark.parametrize("mode", ["minimal", "fullmetric"])
@pytest.mark.parametrize("options", [
    {"fps": float("nan")}, {"fps": float("inf")}, {"fps": 0},
    {"rollout_start_frame": -1}, {"rollout_start_frame": 2},
    {"rollout_start_frame": 0.5}, {"presence_area_ratio": float("nan")},
    {"min_component_area_ratio": float("inf")}, {"presence_area_px": 1.5},
])
def test_fluid_rejects_invalid_configuration(mode, options):
    masks = [np.ones((20, 20), dtype=bool)] * 2
    with pytest.raises(ValueError):
        compute_fluid_sequence_metrics(masks, masks, metric_mode=mode, **{"fps": 24, **options})


def test_boundary_iou_rejects_broadcastable_shapes_and_zero_size():
    with pytest.raises(ValueError, match="matching shapes"):
        boundary_iou(np.ones((1, 20)), np.ones((20, 20)), 1)
    with pytest.raises(ValueError, match="nonempty"):
        boundary_iou(np.zeros((0, 20)), np.zeros((0, 20)), 1)


def _mask(shape=(20, 20), boxes=()):
    mask = np.zeros(shape, dtype=bool)
    for y0, y1, x0, x1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def test_fluid_exact_match_is_perfect():
    masks = [
        _mask(boxes=[(8, 12, 8, 12)]),
        _mask(boxes=[(8, 12, 6, 14)]),
        _mask(boxes=[(7, 13, 5, 15)]),
    ]
    rows, summary = compute_fluid_sequence_metrics(masks, masks, fps=10.0)

    assert len(rows) == 3
    assert summary["raw_iou_rollout_mean"] == 1.0
    assert summary["boundary_chamfer_h_rollout_mean"] == 0.0
    assert summary["boundary_hd95_h_rollout_mean"] == 0.0
    assert summary["boundary_iou_d005h_rollout_mean"] == 1.0
    assert summary["boundary_iou_d010h_rollout_mean"] == 1.0
    assert summary["occupancy_fss_s02h_rollout_mean"] == 1.0
    assert summary["occupancy_fss_s10h_rollout_mean"] == 1.0
    assert summary["temporal_change_fss_s02h_rollout_mean"] == 1.0
    assert summary["temporal_change_fss_s10h_rollout_mean"] == 1.0
    assert summary["temporal_change_transition_count"] == 2
    assert summary["temporal_change_evaluable_transition_count"] == 2
    assert summary["temporal_change_no_event_transition_count"] == 0
    assert summary["centroid_trajectory_error_h_mean"] == 0.0
    assert summary["projected_area_curve_mae"] == 0.0
    assert summary["largest_component_ratio_error"] == 0.0
    assert summary["object_missing_rate"] == 0.0
    assert math.isnan(summary["object_false_positive_rate"])


def test_fluid_minimal_mode_includes_multiscale_core_families():
    small = _mask(boxes=[(6, 14, 7, 13)])
    large = _mask(boxes=[(4, 16, 5, 15)])
    rows, summary = compute_fluid_sequence_metrics(
        [small, large],
        [small, large],
        fps=10.0,
        metric_mode="minimal",
    )
    full_rows, full_summary = compute_fluid_sequence_metrics(
        [small, large],
        [small, large],
        fps=10.0,
        metric_mode="fullmetric",
    )

    assert set(rows[0]) == {
        "frame_idx",
        "time_sec",
        "raw_iou",
        "boundary_chamfer_px",
        "boundary_chamfer_h",
        "boundary_hd95_px",
        "boundary_hd95_h",
        "boundary_iou_d005h",
        "boundary_iou_d010h",
        "occupancy_fss_s02h",
        "occupancy_fss_s10h",
        "temporal_change_fss_s02h",
        "temporal_change_fss_s10h",
        "temporal_change_fss_s02h_reference_clock",
        "temporal_change_fss_s10h_reference_clock",
        "pred_new_observation",
        "temporal_change_anchor_frame",
    }
    expected_summary_keys = {
        "num_frames",
        "rollout_start_frame",
        "evaluated_rollout_frames",
        "raw_iou_rollout_mean",
        "boundary_chamfer_h_rollout_mean",
        "boundary_hd95_h_rollout_mean",
        "boundary_hd95_h_rollout_max",
        "temporal_change_transition_count",
        "temporal_change_repeated_observation_count",
        "temporal_change_evaluable_transition_count",
        "temporal_change_no_event_transition_count",
        "temporal_change_fss_s02h_reference_clock_rollout_mean",
        "temporal_change_fss_s10h_reference_clock_rollout_mean",
    }
    for suffix in ("d005h", "d010h"):
        expected_summary_keys.update({
            f"boundary_iou_{suffix}_tolerance_px",
            f"boundary_iou_{suffix}_rollout_mean",
            f"boundary_iou_{suffix}_rollout_min",
            f"boundary_iou_{suffix}_final",
        })
    for family in ("occupancy_fss", "temporal_change_fss"):
        for suffix in ("s02h", "s10h"):
            expected_summary_keys.update({
                f"{family}_{suffix}_window_px",
                f"{family}_{suffix}_rollout_mean",
                f"{family}_{suffix}_rollout_min",
                f"{family}_{suffix}_final",
            })
    assert set(summary) == expected_summary_keys
    assert summary["boundary_iou_d005h_rollout_mean"] == 1.0
    assert summary["occupancy_fss_s02h_rollout_mean"] == 1.0
    assert summary["temporal_change_fss_s02h_rollout_mean"] == 1.0
    for key, value in summary.items():
        full_value = full_summary[key]
        assert value == full_value or (
            isinstance(value, float)
            and isinstance(full_value, float)
            and math.isnan(value)
            and math.isnan(full_value)
        )
    for minimal_row, full_row in zip(rows, full_rows):
        for key, value in minimal_row.items():
            full_value = full_row[key]
            assert value == full_value or (
                isinstance(value, float)
                and isinstance(full_value, float)
                and math.isnan(value)
                and math.isnan(full_value)
            )


def test_fluid_v4_omits_removed_redundant_metrics():
    mask = _mask(shape=(20, 20), boxes=[(5, 15, 5, 15)])
    rows, summary = compute_fluid_sequence_metrics(
        [mask, mask],
        [mask, mask],
        fps=10.0,
        rollout_start_frame=0,
    )

    removed_summary_keys = {
        "spatiotemporal_iou",
        "occupancy_fss_s01h_rollout_mean",
        "occupancy_fss_s05h_rollout_mean",
        "temporal_change_fss_s01h_rollout_mean",
        "temporal_change_fss_s05h_rollout_mean",
        "peak_area_timing_error_seconds",
        "pred_peak_area_time_seconds",
        "gt_peak_area_time_seconds",
        "fragmentation_ratio_threshold",
        "fragmentation_violation_rate",
    }
    removed_row_keys = {
        "occupancy_fss_s01h",
        "occupancy_fss_s05h",
        "temporal_change_fss_s01h",
        "temporal_change_fss_s05h",
        "fragmentation_violation",
    }
    assert removed_summary_keys.isdisjoint(summary)
    assert removed_row_keys.isdisjoint(rows[0])
    assert "occupancy_fss_s02h_rollout_mean" in summary
    assert "occupancy_fss_s10h_rollout_mean" in summary
    assert "temporal_change_fss_s02h_rollout_mean" in summary
    assert "temporal_change_fss_s10h_rollout_mean" in summary


def test_fluid_projected_area_curve_peak_and_final_errors():
    small = _mask(shape=(10, 10), boxes=[(2, 4, 2, 4)])
    large = _mask(shape=(10, 10), boxes=[(2, 4, 2, 6)])
    gt = [small, large, small]
    pred = [small, small, large]
    _, summary = compute_fluid_sequence_metrics(
        pred,
        gt,
        fps=10.0,
        rollout_start_frame=0,
    )

    assert abs(summary["projected_area_curve_mae"] - (0.08 / 3.0)) < 1e-12
    assert summary["peak_area_error"] == 0.0
    assert abs(summary["final_area_error"] - 0.04) < 1e-12


def test_fluid_missing_and_false_positive_rates_are_conditioned_on_gt_state():
    empty = np.zeros((10, 10), dtype=bool)
    liquid = _mask(shape=(10, 10), boxes=[(2, 5, 2, 5)])
    _, summary = compute_fluid_sequence_metrics(
        [empty, empty, liquid],
        [empty, liquid, empty],
        fps=10.0,
        rollout_start_frame=0,
        presence_area_px=1,
    )

    assert summary["gt_present_frame_count"] == 1
    assert summary["gt_absent_frame_count"] == 2
    assert summary["object_missing_rate"] == 1.0
    assert summary["object_false_positive_rate"] == 0.5


def test_fluid_component_metrics_use_count_and_largest_ratio():
    gt = _mask(boxes=[(5, 9, 5, 9)])
    pred = _mask(boxes=[(5, 7, 5, 9), (12, 14, 5, 9)])
    rows, summary = compute_fluid_sequence_metrics(
        [gt, pred],
        [gt, gt],
        fps=10.0,
        min_component_area_px=1,
    )

    assert rows[1]["pred_component_count"] == 2
    assert rows[1]["gt_component_count"] == 1
    assert rows[1]["pred_largest_component_ratio"] == 0.5
    assert rows[1]["gt_largest_component_ratio"] == 1.0
    assert summary["component_count_mae"] == 1.0
    assert summary["largest_component_ratio_error"] == 0.5


def test_boundary_iou_and_fss_have_explicit_empty_mask_policy():
    empty = np.zeros((31, 31), dtype=bool)
    liquid = _mask(shape=(31, 31), boxes=[(8, 23, 8, 23)])

    assert math.isnan(boundary_iou(empty, empty, distance_px=2))
    assert boundary_iou(liquid, empty, distance_px=2) == 0.0
    assert math.isnan(occupancy_fss(empty, empty, window_px=3))
    assert occupancy_fss(liquid, empty, window_px=3) == 0.0


def test_occupancy_fss_matches_manual_box_window_reference():
    pred = _mask(shape=(7, 7), boxes=[(2, 5, 2, 5)])
    gt = _mask(shape=(7, 7), boxes=[(2, 5, 3, 6)])
    window = 3

    def manual_local_fraction(mask):
        radius = window // 2
        padded = np.pad(mask.astype(np.float64), radius, mode="constant")
        fractions = np.zeros(mask.shape, dtype=np.float64)
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                fractions[y, x] = np.mean(
                    padded[y:y + window, x:x + window]
                )
        return fractions

    pred_fraction = manual_local_fraction(pred)
    gt_fraction = manual_local_fraction(gt)
    expected = 1.0 - (
        np.sum((pred_fraction - gt_fraction) ** 2)
        / np.sum(pred_fraction ** 2 + gt_fraction ** 2)
    )

    assert abs(occupancy_fss(pred, gt, window) - expected) < 1e-7


def test_boundary_iou_and_fss_detect_shift_at_multiple_scales():
    gt = _mask(shape=(101, 101), boxes=[(25, 76, 25, 76)])
    shifted = _mask(shape=(101, 101), boxes=[(25, 76, 29, 80)])

    boundary_narrow = boundary_iou(shifted, gt, distance_px=1)
    boundary_wide = boundary_iou(shifted, gt, distance_px=10)
    fss_pixel = occupancy_fss(shifted, gt, window_px=1)
    fss_large = occupancy_fss(shifted, gt, window_px=21)

    assert 0.0 < boundary_narrow < boundary_wide < 1.0
    assert 0.0 < fss_pixel < fss_large < 1.0


def test_new_fluid_metrics_expose_thin_stream_error_hidden_by_global_iou():
    reservoir = _mask(shape=(101, 101), boxes=[(10, 45, 20, 81)])
    gt = reservoir.copy()
    gt[45:95, 48:53] = True
    prediction_without_stream = reservoir

    rows, summary = compute_fluid_sequence_metrics(
        [prediction_without_stream, prediction_without_stream],
        [gt, gt],
        fps=10.0,
        rollout_start_frame=0,
    )

    assert rows[0]["raw_iou"] > 0.89
    assert rows[0]["boundary_iou_d005h"] < rows[0]["raw_iou"]
    assert rows[0]["occupancy_fss_s02h"] < rows[0]["occupancy_fss_s10h"]
    assert summary["boundary_iou_d005h_tolerance_px"] == 1
    assert summary["boundary_iou_d010h_tolerance_px"] == 1
    assert summary["occupancy_fss_s02h_window_px"] == 3
    assert summary["occupancy_fss_s10h_window_px"] == 11


def test_new_fluid_metrics_are_stable_under_uniform_resolution_scaling():
    def shifted_pair(size):
        gt = _mask(
            shape=(size, size),
            boxes=[
                (
                    int(0.2 * size),
                    int(0.8 * size),
                    int(0.2 * size),
                    int(0.8 * size),
                )
            ],
        )
        pred = _mask(
            shape=(size, size),
            boxes=[
                (
                    int(0.2 * size),
                    int(0.8 * size),
                    int(0.24 * size),
                    int(0.84 * size),
                )
            ],
        )
        return pred, gt

    summaries = []
    for size in (200, 400):
        pred, gt = shifted_pair(size)
        _, summary = compute_fluid_sequence_metrics(
            [pred],
            [gt],
            fps=10.0,
            rollout_start_frame=0,
        )
        summaries.append(summary)

    for metric in [
        "boundary_iou_d005h_rollout_mean",
        "boundary_iou_d010h_rollout_mean",
        "occupancy_fss_s02h_rollout_mean",
        "occupancy_fss_s10h_rollout_mean",
    ]:
        assert abs(summaries[0][metric] - summaries[1][metric]) < 0.002


def test_temporal_change_fss_static_sequence_is_not_applicable():
    static = _mask(shape=(101, 101), boxes=[(25, 76, 25, 76)])
    rows, summary = compute_fluid_sequence_metrics(
        [static, static, static],
        [static, static, static],
        fps=10.0,
        rollout_start_frame=0,
    )

    assert math.isnan(rows[0]["temporal_change_fss_s02h"])
    assert math.isnan(rows[1]["temporal_change_fss_s02h"])
    assert math.isnan(summary["temporal_change_fss_s02h_rollout_mean"])
    assert summary["temporal_change_transition_count"] == 2
    assert summary["temporal_change_evaluable_transition_count"] == 0
    assert summary["temporal_change_no_event_transition_count"] == 2


def test_temporal_change_fss_one_sided_change_is_zero():
    small = _mask(shape=(101, 101), boxes=[(30, 60, 30, 60)])
    large = _mask(shape=(101, 101), boxes=[(20, 70, 20, 70)])
    rows, summary = compute_fluid_sequence_metrics(
        [small, small],
        [small, large],
        fps=10.0,
        rollout_start_frame=0,
    )

    for suffix in ("s02h", "s10h"):
        assert rows[1][f"temporal_change_fss_{suffix}"] == 0.0
        assert summary[f"temporal_change_fss_{suffix}_rollout_mean"] == 0.0
    assert summary["temporal_change_evaluable_transition_count"] == 1


def test_temporal_change_fss_detects_event_delay():
    small = _mask(shape=(101, 101), boxes=[(30, 60, 30, 60)])
    large = _mask(shape=(101, 101), boxes=[(20, 70, 20, 70)])
    gt = [small, large, large]
    delayed = [small, small, large]

    _, exact = compute_fluid_sequence_metrics(
        gt,
        gt,
        fps=10.0,
        rollout_start_frame=0,
    )
    _, shifted = compute_fluid_sequence_metrics(
        delayed,
        gt,
        fps=10.0,
        rollout_start_frame=0,
    )

    assert exact["temporal_change_fss_s02h_rollout_mean"] == 1.0
    assert shifted["temporal_change_fss_s02h_rollout_mean"] == 0.0
    assert shifted["temporal_change_fss_s10h_rollout_mean"] == 0.0


def test_temporal_change_fss_is_scale_aware_and_resolution_stable():
    summaries = []
    for size in (200, 400):
        initial = _mask(
            shape=(size, size),
            boxes=[(
                int(0.2 * size),
                int(0.6 * size),
                int(0.2 * size),
                int(0.6 * size),
            )],
        )
        gt_final = _mask(
            shape=(size, size),
            boxes=[(
                int(0.2 * size),
                int(0.7 * size),
                int(0.2 * size),
                int(0.7 * size),
            )],
        )
        pred_final = _mask(
            shape=(size, size),
            boxes=[(
                int(0.2 * size),
                int(0.7 * size),
                int(0.24 * size),
                int(0.74 * size),
            )],
        )
        _, summary = compute_fluid_sequence_metrics(
            [initial, pred_final],
            [initial, gt_final],
            fps=10.0,
            rollout_start_frame=0,
        )
        summaries.append(summary)

    assert (
        summaries[0]["temporal_change_fss_s02h_rollout_mean"]
        < summaries[0]["temporal_change_fss_s10h_rollout_mean"]
    )
    for suffix in ("s02h", "s10h"):
        metric = f"temporal_change_fss_{suffix}_rollout_mean"
        # Odd-pixel window quantization produces a small finite-resolution gap.
        assert abs(summaries[0][metric] - summaries[1][metric]) < 0.003


def _moving_box_masks(count=12, shape=(40, 60)):
    return [_mask(shape, boxes=[(10, 20, 5 + 3 * t, 15 + 3 * t)]) for t in range(count)]


def test_matched_interval_temporal_change_ignores_repeated_prediction_frames():
    from frame_align import nearest_source_indices
    from metrics_fluid import observation_anchors

    gt = _moving_box_masks()
    indices = nearest_source_indices(len(gt), 12.0, 8, 8.0)  # 8 fps prediction of a 12 fps reference
    new_obs, anchors = observation_anchors(len(gt), indices)
    assert sum(new_obs) == 8 and anchors[0] is None
    # prediction shows exactly the reference at the frames where a new prediction frame appears
    observed = {}
    for t, (idx, is_new) in enumerate(zip(indices, new_obs)):
        if is_new:
            observed[idx] = gt[t]
    pred = [observed[idx] for idx in indices]
    _, matched = compute_fluid_sequence_metrics(pred, gt, fps=12.0, pred_observation_indices=indices)
    assert matched["temporal_change_fss_s02h_rollout_mean"] == 1.0
    assert matched["temporal_change_fss_s10h_rollout_mean"] == 1.0
    assert matched["temporal_change_repeated_observation_count"] == len(gt) - 8
    assert matched["temporal_change_evaluable_transition_count"] == 7
    assert matched["temporal_change_no_event_transition_count"] == 0
    assert matched["temporal_change_fss_s02h_reference_clock_rollout_mean"] < 1.0
    # without indices the repeated frames score zero against a moving reference
    _, naive = compute_fluid_sequence_metrics(pred, gt, fps=12.0)
    assert naive["temporal_change_fss_s02h_rollout_mean"] == matched["temporal_change_fss_s02h_reference_clock_rollout_mean"]
    assert naive["temporal_change_repeated_observation_count"] == 0


def test_matched_interval_reduces_to_reference_clock_at_equal_frame_rate():
    gt = _moving_box_masks()
    pred = [_mask((40, 60), boxes=[(10, 20, 6 + 3 * t, 16 + 3 * t)]) for t in range(len(gt))]
    _, plain = compute_fluid_sequence_metrics(pred, gt, fps=12.0)
    _, indexed = compute_fluid_sequence_metrics(pred, gt, fps=12.0, pred_observation_indices=list(range(len(gt))))
    for key, value in plain.items():
        assert indexed[key] == value or (isinstance(value, float) and math.isnan(value) and math.isnan(indexed[key]))
    assert plain["temporal_change_fss_s02h_rollout_mean"] == plain["temporal_change_fss_s02h_reference_clock_rollout_mean"]


@pytest.mark.parametrize("indices", [[0, 1], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0.5] * 12])
def test_observation_indices_are_validated(indices):
    from metrics_fluid import observation_anchors
    with pytest.raises((ValueError, TypeError)):
        observation_anchors(12, indices)


def test_temporal_change_fss_matches_direct_xor_primitive_average():
    gt = _moving_box_masks()
    pred = [mask.copy() for mask in gt]
    for frame_idx in range(1, len(pred), 2):
        pred[frame_idx] = np.zeros_like(pred[frame_idx])
    _, summary = compute_fluid_sequence_metrics(pred, gt, fps=24.0)
    height = gt[0].shape[0]
    for suffix, ratio in (("s02h", 0.02), ("s10h", 0.10)):
        window = max(1, int(round(height * ratio)))
        if window % 2 == 0:
            window += 1
        direct = [
            occupancy_fss(pred[t] ^ pred[t - 1], gt[t] ^ gt[t - 1], window)
            for t in range(1, len(gt))
        ]
        finite = [value for value in direct if np.isfinite(value)]
        assert summary[f"temporal_change_fss_{suffix}_rollout_mean"] == pytest.approx(
            float(np.mean(finite))
        )
