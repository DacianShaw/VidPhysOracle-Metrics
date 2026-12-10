import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_smoke import build_parser, evaluate
from io_utils import load_gt_opacity, load_gt_sample, save_json
from metrics_smoke import (
    SMOKE_METRIC_PROTOCOL,
    SMOKE_TOTAL_SCORE_PROTOCOL,
    compute_smoke_sequence_metrics,
    compute_smoke_total_score,
    field_geometry,
    optical_depth,
    spread_onset_frame,
    support_geometry,
    threshold_suffix,
    validate_thresholds,
)
from tools.smoke_controls import CONTROL_SPECS, build_control, perturb_field


def _disc(shape, center, radius, value=1.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    field = np.zeros(shape, dtype=np.float32)
    field[(yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2] = value
    return field


def _growing_alpha(count=8, shape=(64, 96)):
    """Disc of soft opacity that starts growing at frame 4."""
    fields = []
    for t in range(count):
        radius = 8 + 3 * max(t - 3, 0)
        core = _disc(shape, (40, 48), radius, 0.9)
        halo = _disc(shape, (40, 48), radius + 4, 0.3)
        fields.append(np.maximum(core, halo))
    return fields


def test_optical_depth_and_saturation():
    field = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    depth = optical_depth(field, saturation=0.999)
    assert depth[0, 0] == 0.0
    assert depth[0, 1] == pytest.approx(np.log(2.0), rel=1e-5)
    assert depth[0, 2] == pytest.approx(-np.log(1 - 0.999), rel=1e-4)
    with pytest.raises(ValueError):
        optical_depth(np.array([[1.5]]))
    with pytest.raises(ValueError):
        optical_depth(field, saturation=1.0)


def test_support_and_field_geometry():
    mask = np.zeros((40, 60), dtype=bool)
    mask[10:20, 20:30] = True
    geometry = support_geometry(mask, 40)
    assert geometry["area"] == pytest.approx(100 / 2400)
    assert geometry["centroid_x_h"] == pytest.approx(24.5 / 40)
    assert geometry["centroid_y_h"] == pytest.approx(14.5 / 40)
    assert geometry["top_h"] == pytest.approx((40 - 10) / 40)
    # RMS radius of a 10x10 square about its centre: sqrt(2 * var) with var = (100-1)/12
    assert geometry["spread_rms_h"] == pytest.approx(np.sqrt(2 * 99 / 12) / 40, rel=1e-6)
    assert np.isnan(support_geometry(np.zeros((4, 4), dtype=bool), 4)["spread_rms_h"])
    weighted = field_geometry(mask.astype(np.float32) * 0.25, 40)
    assert weighted["centroid_x_h"] == pytest.approx(geometry["centroid_x_h"])


def test_thresholds_and_onset():
    assert validate_thresholds([0.1, 0.25, 0.5]) == (0.1, 0.25, 0.5)
    assert threshold_suffix(0.25) == "t025"
    for bad in ([], [0.0], [1.0], [0.5, 0.1], [0.1, 0.1], [float("nan")]):
        with pytest.raises(ValueError):
            validate_thresholds(bad)
    curve = [1.0, 1.0, 1.05, 1.2, 1.4]
    assert spread_onset_frame(curve, 1, 0.10) == 3
    assert spread_onset_frame([1.0] * 5, 1, 0.10) is None
    assert spread_onset_frame([0.0, 0.0, 1.0], 1, 0.10) is None


def test_identity_prediction_is_perfect_on_its_level_set_only():
    alpha = _growing_alpha()
    pred = [field > 0.10 for field in alpha]
    rows, summary = compute_smoke_sequence_metrics(pred, alpha, fps=8.0)
    assert summary["protocol"] == SMOKE_METRIC_PROTOCOL
    assert summary["raw_iou_rollout_mean_t010"] == 1.0
    assert summary["occupancy_fss_s02h_rollout_mean_t010"] == 1.0
    assert summary["temporal_change_fss_s10h_rollout_mean_t010"] == 1.0
    assert summary["spread_rms_h_curve_mae_t010"] == 0.0
    assert summary["spread_onset_time_error_seconds_t010"] == 0.0
    assert summary["spread_onset_matched_t010"] is True
    assert summary["raw_iou_rollout_mean_t050"] < 1.0  # halo lies below 0.5
    assert summary["principal_threshold"] == 0.25
    assert summary["raw_iou_rollout_mean"] == summary["raw_iou_rollout_mean_t025"]
    custom = compute_smoke_sequence_metrics(pred, alpha, fps=8.0, principal_threshold=0.5)[1]
    assert custom["raw_iou_rollout_mean"] == custom["raw_iou_rollout_mean_t050"] < 1.0
    with pytest.raises(ValueError, match="principal_threshold"):
        compute_smoke_sequence_metrics(pred, alpha, fps=8.0, principal_threshold=0.3)
    assert summary["spread_onset_missing"] is False
    assert summary["gt_field_optical_depth_final_ratio"] > 1.0
    assert summary["gt_field_saturated_fraction_max"] == 0.0
    assert len(rows) == 3 * len(alpha)
    assert {row["support_threshold"] for row in rows} == {0.1, 0.25, 0.5}
    assert rows[0]["gt_field_mean_opacity"] == pytest.approx(float(alpha[0].mean()))


def test_frozen_prediction_misses_onset_and_change():
    alpha = _growing_alpha()
    pred = [alpha[0] > 0.10] * len(alpha)
    _, summary = compute_smoke_sequence_metrics(pred, alpha, fps=8.0)
    assert summary["temporal_change_fss_s02h_rollout_mean_t010"] == 0.0
    assert summary["spread_onset_missing_t010"] is True
    assert summary["spread_onset_time_error_seconds_t010"] is None
    assert summary["spread_rms_h_curve_mae_t010"] > 0.0
    assert summary["raw_iou_rollout_mean_t010"] < 1.0


@pytest.mark.parametrize("bad", [
    {"fps": 0}, {"rollout_start_frame": 8}, {"rollout_start_frame": -1}, {"onset_ratio": 0},
    {"support_thresholds": [0.5, 0.1]}, {"saturation": 1.0},
    {"support_thresholds": [0.1, 0.251, 0.5]}, {"principal_threshold": 0.251},
])
def test_rejects_invalid_configuration(bad):
    alpha = _growing_alpha()
    pred = [field > 0.1 for field in alpha]
    with pytest.raises(ValueError):
        compute_smoke_sequence_metrics(pred, alpha, **{"fps": 8.0, **bad})


def test_rejects_shape_and_range_errors():
    alpha = _growing_alpha()
    with pytest.raises(ValueError, match="lengths differ"):
        compute_smoke_sequence_metrics([alpha[0] > 0.1], alpha, fps=8.0)
    with pytest.raises(ValueError, match="one image shape"):
        compute_smoke_sequence_metrics([np.zeros((4, 4), dtype=bool)] * len(alpha), alpha, fps=8.0)
    bad = [field.copy() for field in alpha]
    bad[0][0, 0] = 1.5
    with pytest.raises(ValueError, match="within"):
        compute_smoke_sequence_metrics([f > 0.1 for f in alpha], bad, fps=8.0)


def _write_opacity(path, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.round(field * 65535).astype(np.uint16))


def _write_video(path, frames_bgr, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (frames_bgr[0].shape[1], frames_bgr[0].shape[0]))
    assert writer.isOpened()
    for frame in frames_bgr:
        writer.write(frame)
    writer.release()


def _make_gt_sample(root, alpha, fps=8, occluder=None):
    root.mkdir(parents=True)
    count = len(alpha)
    height, width = alpha[0].shape
    metadata = {
        "fps": fps, "width": width, "height": height, "num_frames": count,
        "objects": [{"obj_id": 1, "name": "smoke", "source_type": "fluid"}],
        "fluid_kind": "smoke", "rgb_dir": "frames/rgb", "render_video": "render.avi",
        "mask_layout": "single_binary", "fluid_mask_dir": "frames/smoke_mask",
        "smoke_opacity_dir": "frames/mask/1", "opacity_pass_metadata": "render_assets/pass_metadata.json",
    }
    if occluder is not None:
        metadata["smoke_occluder_opacity_dirs"] = ["frames/mask/2"]
        for idx in range(count):
            _write_opacity(root / "frames" / "mask" / "2" / f"frame_{idx:04d}.png", occluder)
    save_json(root / "metadata.json", metadata)
    save_json(root / "render_assets" / "pass_metadata.json", {"mask": {"encoding": "opacity_0_1", "truncation_floor": 0.002}})
    frames = []
    for idx, field in enumerate(alpha):
        _write_opacity(root / "frames" / "mask" / "1" / f"frame_{idx:04d}.png", field)
        rgb = np.full((height, width, 3), 40, dtype=np.uint8)
        rgb[..., 1] = (40 + 200 * field).astype(np.uint8)
        (root / "frames" / "rgb").mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(root / "frames" / "rgb" / f"frame_{idx:04d}.png"), rgb)
        frames.append(rgb)
    _write_video(root / "render.avi", frames, fps)
    return frames


def _make_pred_sample(root, masks, frames, fps=8):
    root.mkdir(parents=True)
    height, width = masks[0].shape
    save_json(root / "metadata.json", {
        "fps": fps, "width": width, "height": height, "num_frames": len(masks),
        "objects": [{"obj_id": 1, "name": "smoke"}], "mask_layout": "single_binary",
        "fluid_mask_dir": "frames/smoke_mask", "render_video": "render.avi",
    })
    for idx, mask in enumerate(masks):
        path = root / "frames" / "smoke_mask" / f"frame_{idx:04d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), mask.astype(np.uint8) * 255)
    _write_video(root / "render.avi", frames, fps)


def test_opacity_loader_applies_floor_and_rejects_missing_or_wrong_shape(tmp_path):
    alpha = _growing_alpha(count=3)
    alpha[0][0, 0] = 0.001  # below the floor
    _make_gt_sample(tmp_path / "gt", alpha)
    sample = load_gt_sample(tmp_path / "gt")
    fields = load_gt_opacity(sample, floor=0.002)
    assert len(fields) == 3 and fields[0].dtype == np.float32
    assert fields[0][0, 0] == 0.0
    assert fields[1].max() == pytest.approx(0.9, abs=1e-4)
    with pytest.raises(ValueError):
        load_gt_opacity(sample, floor=1.0)
    (tmp_path / "gt" / "frames" / "mask" / "1" / "frame_0002.png").unlink()
    with pytest.raises(FileNotFoundError):
        load_gt_opacity(sample, floor=0.002)
    _write_opacity(tmp_path / "gt" / "frames" / "mask" / "1" / "frame_0002.png", np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        load_gt_opacity(sample, floor=0.002)


def test_evaluate_smoke_with_annotated_prediction_sample(tmp_path):
    alpha = _growing_alpha()
    frames = _make_gt_sample(tmp_path / "gt", alpha)
    delayed = [alpha[max(t - 2, 0)] > 0.10 for t in range(len(alpha))]
    _make_pred_sample(tmp_path / "pred", delayed, frames)
    out = tmp_path / "out"
    summary = evaluate(build_parser().parse_args([
        "--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred"),
        "--output_dir", str(out),
    ]))
    assert summary["protocol"] == SMOKE_METRIC_PROTOCOL
    assert summary["fluid_kind"] == "smoke" and summary["prediction_observer"] == "binary_visible_support"
    assert summary["declared_opacity_pass"]["truncation_floor"] == 0.002
    assert summary["evaluated_frames"] == len(alpha)
    assert summary["spread_onset_time_error_seconds_t010"] == pytest.approx(2 / 8)
    assert summary["principal_threshold"] == 0.25
    assert summary["raw_iou_rollout_mean"] == summary["raw_iou_rollout_mean_t025"]
    assert 0.0 < summary["raw_iou_rollout_mean_t010"] < 1.0
    assert "fluid_total_score" not in summary and "legacy_totals_enabled" not in summary
    saved = json.loads((out / "sample_smoke_metrics.json").read_text())
    assert saved["objects"][0]["object_name"] == "smoke"
    assert (out / "per_frame_smoke_metrics.csv").exists() and (out / "per_object_smoke_metrics.csv").exists()
    with pytest.raises(ValueError, match="cannot be combined"):
        evaluate(build_parser().parse_args([
            "--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred"),
            "--generated_masks_dir", str(tmp_path / "pred"), "--output_dir", str(tmp_path / "out2"),
        ]))


def test_evaluate_smoke_requires_opacity_pass(tmp_path):
    alpha = _growing_alpha(count=3)
    frames = _make_gt_sample(tmp_path / "gt", alpha)
    meta = json.loads((tmp_path / "gt" / "metadata.json").read_text())
    del meta["smoke_opacity_dir"]
    save_json(tmp_path / "gt" / "metadata.json", meta)
    _make_pred_sample(tmp_path / "pred", [f > 0.1 for f in alpha], frames)
    with pytest.raises(ValueError, match="smoke_opacity_dir"):
        evaluate(build_parser().parse_args([
            "--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred"),
            "--output_dir", str(tmp_path / "out"),
        ]))


def test_controls_have_declared_effects():
    alpha = np.stack(_growing_alpha())
    height = alpha.shape[1]
    assert perturb_field("identity", alpha) is alpha
    assert np.array_equal(perturb_field("freeze_start", alpha)[5], alpha[0])
    assert np.array_equal(perturb_field("delay3", alpha)[5], alpha[2])
    assert np.array_equal(perturb_field("stretch_x2", alpha)[7], alpha[3])
    shifted = perturb_field("shift_005h", alpha)
    dx = support_geometry(shifted[0] > 0.1, height)["centroid_x_h"] - support_geometry(alpha[0] > 0.1, height)["centroid_x_h"]
    assert dx == pytest.approx(round(0.05 * height) / height, abs=1e-6)
    assert perturb_field("fade_050", alpha).max() == pytest.approx(0.45, abs=1e-6)
    assert perturb_field("blur_002h", alpha).max() <= alpha.max()
    support, info = build_control("dilate_001h", alpha, 0.10)
    assert info["is_nuisance"] and support[0].sum() > (alpha[0] > 0.10).sum()
    for name in CONTROL_SPECS:
        support, _ = build_control(name, alpha, 0.10)
        assert support.shape == alpha.shape and support.dtype == bool
    with pytest.raises(ValueError):
        build_control("nope", alpha, 0.10)


def test_experimental_total_identity_freeze_and_missing_without_changing_raw_metrics():
    alpha = _growing_alpha()
    identity = [field > .25 for field in alpha]
    old_rows, old = compute_smoke_sequence_metrics(identity, alpha, fps=8)
    rows, scored = compute_smoke_sequence_metrics(identity, alpha, fps=8, include_total_score=True)
    assert "smoke_total_score" not in old
    # Compare all finite/undefined raw outputs, not just the inputs of the total.
    from io_utils import json_finite_or_none
    assert json_finite_or_none(rows) == json_finite_or_none(old_rows)
    assert json_finite_or_none({k: scored[k] for k in old}) == json_finite_or_none(old)
    assert scored["smoke_total_score"] == 100.0
    assert scored["smoke_total_score_valid"] is True
    for pred in ([identity[0]] * len(alpha), [np.zeros_like(identity[0])] * len(alpha)):
        result = compute_smoke_sequence_metrics(pred, alpha, fps=8, include_total_score=True)[1]
        assert result["smoke_total_score_valid"] is True
        assert result["smoke_total_score"] == 0.0  # a missing prediction is not missing evidence
    delayed = [identity[max(0, t-2)] for t in range(len(alpha))]
    delayed_result = compute_smoke_sequence_metrics(delayed, alpha, fps=8, include_total_score=True)[1]
    assert 0 < delayed_result["smoke_total_score"] < 100
    scored["smoke_total_score_protocol"]["category_weights"]["spatial"] = 0.9
    assert SMOKE_TOTAL_SCORE_PROTOCOL["category_weights"]["spatial"] == 0.5


@pytest.mark.parametrize("kind", ["static", "static_with_pred_flicker", "empty_gt"])
def test_total_eligibility_depends_on_gt_not_prediction(kind):
    moving = _growing_alpha()
    alpha = [moving[0]] * len(moving)
    pred = [a > .25 for a in (moving if kind != "static" else alpha)]
    if kind == "empty_gt":
        alpha = [np.zeros_like(a) for a in alpha]
    result = compute_smoke_sequence_metrics(pred, alpha, fps=8, include_total_score=True)[1]
    assert result["smoke_total_score"] is None
    assert result["smoke_total_score_valid"] is False
    assert result["smoke_total_score_reason"] == (
        "no_visible_gt_rollout" if kind == "empty_gt" else "no_gt_support_change"
    )


def test_total_gt_change_uses_matched_observation_intervals():
    a = _disc((32, 48), (16, 18), 6, .9)
    b = _disc((32, 48), (16, 23), 6, .9)
    alpha = [a, b, a, b, a]
    pred = [a > .25] * 5
    native = compute_smoke_sequence_metrics(pred, alpha, fps=8, include_total_score=True)[1]
    matched = compute_smoke_sequence_metrics(
        pred, alpha, fps=8, include_total_score=True, pred_observation_indices=[0,0,1,1,2],
    )[1]
    assert native["smoke_score_gt_change_transition_count"] == 4
    assert native["smoke_total_score"] == 0.0
    assert matched["smoke_score_gt_change_transition_count"] == 0
    assert matched["smoke_total_score_reason"] == "no_gt_support_change"


@pytest.mark.parametrize("key,value", [
    ("raw_iou_rollout_mean", None), ("raw_iou_rollout_mean", True),
    ("occupancy_fss_s10h_rollout_mean", float("nan")),
    ("occupancy_fss_s10h_rollout_mean", float("inf")),
    ("temporal_change_fss_s10h_rollout_mean", -0.1),
    ("temporal_change_fss_s10h_rollout_mean", 1.01),
    ("temporal_change_fss_s10h_rollout_mean", "0.5"),
])
def test_total_never_fills_or_reweights_invalid_required_terms(key, value):
    summary = {
        "protocol": SMOKE_METRIC_PROTOCOL, "principal_threshold": .25,
        "support_thresholds": [.1,.25,.5], "rollout_start_frame": 1,
        "raw_iou_rollout_mean": .8, "occupancy_fss_s10h_rollout_mean": .9,
        "temporal_change_fss_s10h_rollout_mean": .7,
    }
    summary[key] = value
    result = compute_smoke_total_score(summary, gt_visible_frame_count=7,
                                      gt_change_transition_count=4, full_reference_coverage=True)
    assert result["smoke_total_score"] is None
    assert result["smoke_total_score_reason"] == "invalid_required_metric"


@pytest.mark.parametrize("options,reason", [
    ({"full_reference_coverage": False}, "incomplete_gt_rollout"),
    ({"principal_threshold": .5}, "unsupported_reference_threshold"),
    ({"support_thresholds": [.1,.251,.5], "principal_threshold": .251}, "unsupported_reference_threshold"),
    ({"rollout_start_frame": 0}, "unsupported_rollout_start"),
])
def test_total_rejects_protocol_changes_and_partial_coverage(options, reason):
    alpha = _growing_alpha()
    result = compute_smoke_sequence_metrics([a > .25 for a in alpha], alpha, fps=8,
                                            include_total_score=True, **options)[1]
    assert result["smoke_total_score"] is None
    assert result["smoke_total_score_reason"] == reason


@pytest.mark.parametrize("short_prediction", [False, True])
def test_evaluate_smoke_total_opt_in_and_json_csv_export(tmp_path, short_prediction):
    import csv
    alpha = _growing_alpha()
    frames = _make_gt_sample(tmp_path / "gt", alpha)
    count = 6 if short_prediction else len(alpha)
    _make_pred_sample(tmp_path / "pred", [a > .25 for a in alpha[:count]], frames[:count])
    args = ["--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred")]
    base = evaluate(build_parser().parse_args(args + ["--output_dir", str(tmp_path / "base")]))
    assert "smoke_total_score" not in base
    output = tmp_path / "total"
    result = evaluate(build_parser().parse_args(args + ["--output_dir", str(output), "--smoke_total"]))
    saved = json.loads((output / "sample_smoke_metrics.json").read_text())
    assert result["smoke_total_score_valid"] is (not short_prediction)
    assert saved["smoke_total_score"] == (None if short_prediction else 100.0)
    assert saved["smoke_total_score_reason"] == ("incomplete_gt_rollout" if short_prediction else "ok")
    assert saved["smoke_total_score_valid"] is saved["objects"][0]["smoke_total_score_valid"]
    assert saved["smoke_total_score_protocol"]["name"] == "smoke_support_total_v2"
    assert result["raw_iou_rollout_mean"] == base["raw_iou_rollout_mean"]
    with (output / "per_object_smoke_metrics.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["smoke_total_score"] == ("" if short_prediction else "100.0")


@pytest.mark.parametrize("include_total", [False, True])
def test_control_cli_total_and_occluders_after_dilation(tmp_path, monkeypatch, include_total):
    import csv
    from tools.smoke_controls import main

    alpha = []
    for t in range(6):
        field = np.zeros((32, 48), dtype=np.float32)
        field[10:20, 10:20 + t] = 0.9
        alpha.append(field)
    occluder = np.zeros_like(alpha[0])
    occluder[14:16, 14:16] = 1.0
    _make_gt_sample(tmp_path / "gt", alpha, occluder=occluder)
    output = tmp_path / "controls"
    argv = ["smoke_controls.py", "--gt_sample_dir", str(tmp_path / "gt"),
            "--output_dir", str(output), "--controls", "identity", "freeze_start", "dilate_001h"]
    monkeypatch.setattr(sys, "argv", argv + (["--smoke_total"] if include_total else []))
    main()
    summaries = json.loads((output / "controls_summary.json").read_text())
    by_name = {row["control"]: row for row in summaries}
    if include_total:
        assert by_name["identity"]["smoke_total_score"] == 100.0
        assert by_name["freeze_start"]["smoke_total_score"] == 0.0
        assert 0 < by_name["dilate_001h"]["smoke_total_score"] < 100
        assert all(row["smoke_total_score_valid"] for row in summaries)
    else:
        assert all("smoke_total_score" not in row for row in summaries)
    assert ("smoke_total_score" in (output / "response_table.md").read_text()) == include_total
    with (output / "per_frame_dilate_001h.csv").open() as stream:
        for row in csv.DictReader(stream):
            width = 10 + int(row["frame_idx"])
            # Radius-1 cross dilation adds 2*w + 2*h pixels to a rectangle.
            # The four actor pixels stay excluded after this transformation.
            expected_area = (10 * width + 2 * width + 20 - 4) / (32 * 48)
            assert float(row["pred_projected_area"]) == pytest.approx(expected_area)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["control_protocol"] == "smoke_opacity_controls_v2"
    assert manifest["smoke_total_enabled"] is include_total


def test_moving_occluder_cannot_give_a_frozen_prediction_temporal_credit():
    alpha = _growing_alpha()
    visible = [np.ones_like(field, dtype=bool) for field in alpha]
    for t, valid in enumerate(visible):
        valid[35:45, 44 + t:47 + t] = False
    frozen = [alpha[0] > .25] * len(alpha)
    result = compute_smoke_sequence_metrics(
        frozen, alpha, fps=8, valid_masks=visible, include_total_score=True,
    )[1]
    assert result["smoke_score_gt_change_transition_count"] > 0
    assert result["smoke_total_score_valid"] is True
    assert result["smoke_total_score"] == 0.0
    assert result["temporal_change_fss_s10h_rollout_mean"] == 0.0
    identity = compute_smoke_sequence_metrics(
        [field > .25 for field in alpha], alpha, fps=8,
        valid_masks=visible, include_total_score=True,
    )[1]
    assert identity["smoke_total_score"] == 100.0
    for bad in (visible[:-1], [np.ones((4, 4), dtype=bool)] * len(alpha)):
        with pytest.raises(ValueError, match="valid_masks"):
            compute_smoke_sequence_metrics(frozen, alpha, fps=8, valid_masks=bad)


def test_cli_static_smoke_with_moving_occluder_has_no_gt_dynamics(tmp_path):
    alpha = [_growing_alpha()[0]] * 8
    occluders = []
    for t in range(len(alpha)):
        occ = np.zeros_like(alpha[0])
        occ[35:45, 44 + t:47 + t] = 1.0
        occluders.append(occ)
    frames = _make_gt_sample(tmp_path / "gt", alpha, occluder=occluders[0])
    for t, occ in enumerate(occluders):
        _write_opacity(tmp_path / "gt" / "frames" / "mask" / "2" / f"frame_{t:04d}.png", occ)
    _make_pred_sample(tmp_path / "pred", [field > .25 for field in alpha], frames)
    result = evaluate(build_parser().parse_args([
        "--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred"),
        "--output_dir", str(tmp_path / "out"), "--smoke_total",
    ]))
    assert result["raw_iou_rollout_mean"] == 1.0
    assert result["smoke_total_score"] is None
    assert result["smoke_total_score_reason"] == "no_gt_support_change"
    assert result["smoke_score_gt_change_transition_count"] == 0
    assert result["temporal_change_visibility"] == "common_observable_endpoints"


def test_declared_occluders_are_excluded_on_both_sides(tmp_path):
    alpha = _growing_alpha()
    occluder = np.zeros_like(alpha[0])
    occluder[38:43, 46:51] = 1.0  # opaque body inside the smoke
    frames = _make_gt_sample(tmp_path / "gt", alpha, occluder=occluder)
    pred = [field > 0.10 for field in alpha]  # observer sees smoke everywhere, including the body region
    _make_pred_sample(tmp_path / "pred", pred, frames)
    common = ["--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred")]
    excluded = evaluate(build_parser().parse_args(common + ["--output_dir", str(tmp_path / "a")]))
    assert excluded["occluder_opacity_dirs"] == ["frames/mask/2"]
    assert excluded["occluded_fraction_mean"] == pytest.approx(25 / (64 * 96))
    assert excluded["raw_iou_rollout_mean_t010"] == 1.0
    ignored = evaluate(build_parser().parse_args(common + ["--ignore_occluders", "--output_dir", str(tmp_path / "b")]))
    assert ignored["occluder_opacity_dirs"] == [] and ignored["occluded_fraction_mean"] == 0.0
    assert ignored["raw_iou_rollout_mean_t010"] == 1.0  # identical inputs, so no difference without an occluder
    # a prediction that omits the body region is penalised only when occluders are ignored
    pred_omit = [mask & (occluder < 0.5) for mask in pred]
    _make_pred_sample(tmp_path / "pred_omit", pred_omit, frames)
    common = ["--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred_omit")]
    with_occ = evaluate(build_parser().parse_args(common + ["--output_dir", str(tmp_path / "c")]))
    without = evaluate(build_parser().parse_args(common + ["--ignore_occluders", "--output_dir", str(tmp_path / "d")]))
    assert with_occ["raw_iou_rollout_mean_t010"] == 1.0
    assert without["raw_iou_rollout_mean_t010"] < 1.0


def test_evaluate_smoke_matches_intervals_for_a_slower_prediction(tmp_path):
    from frame_align import evaluated_frame_count, nearest_source_indices
    from metrics_fluid import observation_anchors

    alpha = _growing_alpha(count=12)
    frames = _make_gt_sample(tmp_path / "gt", alpha, fps=12)
    evaluated = evaluated_frame_count(12, 12.0, 8, 8.0)
    indices = nearest_source_indices(evaluated, 12.0, 8, 8.0)
    new_obs, _ = observation_anchors(evaluated, indices)
    observed = {idx: t for t, (idx, is_new) in enumerate(zip(indices, new_obs)) if is_new}
    pred_masks = [alpha[observed[j]] > 0.10 for j in range(8)]
    _make_pred_sample(tmp_path / "pred", pred_masks, [frames[observed[j]] for j in range(8)], fps=8)
    summary = evaluate(build_parser().parse_args([
        "--gt_sample_dir", str(tmp_path / "gt"), "--pred_sample_dir", str(tmp_path / "pred"),
        "--output_dir", str(tmp_path / "out"),
    ]))
    assert summary["evaluated_frames"] == evaluated and summary["pred_fps"] == 8
    assert summary["temporal_change_intervals"] == "matched_prediction_observations"
    assert summary["pred_new_observation_frame_count"] == 8
    assert summary["temporal_change_fss_s02h_rollout_mean_t010"] == 1.0
    assert summary["temporal_change_fss_s10h_rollout_mean_t010"] == 1.0
    assert summary["temporal_change_fss_s02h_reference_clock_rollout_mean_t010"] < 1.0
    assert summary["temporal_change_repeated_observation_count_t010"] == evaluated - 8


def test_smoke_rejects_duplicate_pred_names_and_excludes_occluded_sam2_prompt(tmp_path):
    alpha = _growing_alpha(count=3)
    full_occ = np.ones_like(alpha[0])
    frames = _make_gt_sample(tmp_path / "gt", alpha, occluder=full_occ)
    _make_pred_sample(tmp_path / "pred", [field > 0.25 for field in alpha], frames)

    # Duplicate display names in annotated prediction sample must raise.
    pred_meta_path = tmp_path / "pred" / "metadata.json"
    pred_meta = json.loads(pred_meta_path.read_text())
    pred_meta["objects"] = [
        {"obj_id": 1, "name": "smoke"},
        {"obj_id": 2, "name": "smoke"},
    ]
    pred_meta_path.write_text(json.dumps(pred_meta))
    with pytest.raises(ValueError, match="duplicate object name"):
        evaluate(build_parser().parse_args([
            "--gt_sample_dir", str(tmp_path / "gt"),
            "--pred_sample_dir", str(tmp_path / "pred"),
            "--output_dir", str(tmp_path / "out_dup"),
        ]))

    # Frame-0 SAM2 prompt intersected with occluder is empty and fails before SAM2 is called.
    with pytest.raises(ValueError, match="empty on frame 0"):
        evaluate(build_parser().parse_args([
            "--gt_sample_dir", str(tmp_path / "gt"),
            "--pred_video", str(tmp_path / "pred" / "render.avi"),
            "--sam2_checkpoint", str(tmp_path / "unused.pt"),
            "--sam2_model_cfg", "unused.yaml",
            "--output_dir", str(tmp_path / "out_occ"),
        ]))


def test_smoke_final_error_is_nan_when_final_frame_absent_and_controls_threshold():
    import tools.smoke_controls as controls

    alpha = _growing_alpha(count=4)
    pred = [field > 0.25 for field in alpha]
    pred[-1] = np.zeros_like(pred[-1], dtype=bool)  # absent support at final frame
    _, summary = compute_smoke_sequence_metrics(pred, alpha, fps=8)
    assert math.isnan(summary["spread_rms_h_final_error_t025"])
    assert math.isnan(summary["top_h_final_error_t025"])

    stack = np.stack(alpha).astype(np.float32)
    _, info_005 = controls.build_control("observer_t005", stack, 0.25)
    _, info_015 = controls.build_control("observer_t015", stack, 0.25)
    _, info_id = controls.build_control("identity", stack, 0.25)
    assert info_005["observer_threshold"] == pytest.approx(0.05)
    assert info_015["observer_threshold"] == pytest.approx(0.15)
    assert info_id["observer_threshold"] == pytest.approx(0.25)
