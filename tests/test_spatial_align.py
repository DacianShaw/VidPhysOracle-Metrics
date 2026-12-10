import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_fluid import build_parser as build_fluid_parser
from evaluate_rigidbench import build_parser as build_rigid_parser
from evaluate_softbody import build_parser as build_softbody_parser
from io_utils import write_rgb
from metrics_perceptual import compute_perceptual_metrics
from prepare_fluid_masks import build_parser as build_fluid_prepare_parser
from spatial_align import (
    build_spatial_transform,
    validate_spatial_transform_metadata,
    write_spatial_transform_artifacts,
)


def _bbox_wh(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.where(mask)
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def test_strict_policy_rejects_aspect_ratio_mismatch():
    with pytest.raises(ValueError, match="aspect ratios differ"):
        build_spatial_transform(100, 50, 100, 100, policy="strict")


def test_strict_policy_uniformly_scales_matching_aspect_ratio():
    transform = build_spatial_transform(100, 50, 200, 100, policy="strict")
    assert transform.mode == "uniform_scale"
    assert transform.scale_x == 2.0
    assert transform.scale_y == 2.0
    assert np.all(transform.valid_target_mask())

    points = np.array([[0.0, 0.0], [50.0, 25.0]], dtype=np.float32)
    transformed = transform.apply_points(points)
    assert np.allclose(transformed, [[0.5, 0.5], [100.5, 50.5]])


def test_letterbox_preserves_shape_and_marks_valid_region():
    transform = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    assert transform.mode == "letterbox"
    assert transform.offset_x == 0
    assert transform.offset_y == 25

    mask = np.zeros((50, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 25), 10, 1, -1)
    transformed = transform.apply_mask(mask)
    assert _bbox_wh(mask > 0) == (21, 21)
    assert _bbox_wh(transformed) == (21, 21)

    valid = transform.valid_target_mask()
    assert np.mean(valid) == 0.5
    assert not np.any(valid[:25])
    assert np.all(valid[25:75])
    assert not np.any(valid[75:])


def test_center_crop_uses_centered_uniform_mapping():
    transform = build_spatial_transform(100, 50, 50, 50, policy="center_crop")
    assert transform.mode == "center_crop"
    assert transform.offset_x == -25
    assert transform.offset_y == 0
    assert np.all(transform.valid_target_mask())
    assert np.allclose(transform.apply_points(np.array([[25.0, 0.0]])), [[0.0, 0.0]])


def test_stretch_legacy_is_explicit_and_anisotropic():
    with pytest.warns(RuntimeWarning, match="distort physical shape"):
        transform = build_spatial_transform(
            100, 50, 100, 100, policy="stretch_legacy"
        )
    assert transform.mode == "stretch_legacy"
    assert transform.scale_x == 1.0
    assert transform.scale_y == 2.0

    mask = np.zeros((50, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 25), 10, 1, -1)
    width, height = _bbox_wh(transform.apply_mask(mask))
    assert width == 21
    assert height > 40


def test_letterbox_prompt_inverse_round_trip_at_unit_scale():
    transform = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    native = np.zeros((50, 100), dtype=bool)
    native[10:30, 20:60] = True
    gt_space = transform.apply_mask(native)
    recovered = transform.apply_target_mask_to_source(gt_space)
    assert np.array_equal(recovered, native)


def test_source_artifact_shape_must_match_prediction_video():
    transform = build_spatial_transform(100, 50, 200, 100, policy="strict")
    wrong_shape = np.zeros((100, 200), dtype=bool)
    with pytest.raises(ValueError, match="native shape"):
        transform.apply_mask(wrong_shape)


def test_letterbox_depth_uses_nan_outside_valid_region():
    transform = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    depth = np.ones((50, 100), dtype=np.float32)
    transformed = transform.apply_depth(depth)
    assert np.all(np.isnan(transformed[:25]))
    assert np.all(transformed[25:75] == 1.0)
    assert np.all(np.isnan(transformed[75:]))


def test_spatial_artifacts_are_reviewable(tmp_path):
    transform = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    metadata = write_spatial_transform_artifacts(transform, tmp_path)
    assert metadata["format"] == "world_model_spatial_transform_v2"
    assert metadata["interpolation"]["mask"] == "nearest_exact_pixel_center"
    assert metadata["valid_target_fraction"] == 0.5
    assert (tmp_path / "spatial_transform.json").exists()
    assert (tmp_path / "spatial_valid_region.png").exists()
    saved = json.loads((tmp_path / "spatial_transform.json").read_text())
    assert saved["source_to_target_matrix"] == metadata["source_to_target_matrix"]


def test_prepared_spatial_mapping_must_match_evaluator():
    prepared = build_spatial_transform(
        100, 50, 100, 100, policy="letterbox"
    ).to_dict()
    same = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    validate_spatial_transform_metadata(prepared, same, context="test artifact")

    different = build_spatial_transform(100, 50, 100, 100, policy="center_crop")
    with pytest.raises(ValueError, match="different prediction-to-GT"):
        validate_spatial_transform_metadata(
            prepared,
            different,
            context="test artifact",
        )


def test_perceptual_metrics_ignore_pixels_outside_valid_region(tmp_path):
    gt = np.zeros((16, 16, 3), dtype=np.uint8)
    pred = gt.copy()
    pred[:4] = 255
    pred_path = tmp_path / "pred.png"
    gt_path = tmp_path / "gt.png"
    write_rgb(pred_path, pred)
    write_rgb(gt_path, gt)

    valid = np.ones((16, 16), dtype=bool)
    valid[:4] = False
    unmasked = compute_perceptual_metrics(
        pred_path,
        gt_path,
        compute_lpips=False,
    )
    masked = compute_perceptual_metrics(
        pred_path,
        gt_path,
        compute_lpips=False,
        valid_mask=valid,
    )
    assert unmasked["ssim"] < 1.0
    assert masked["ssim"] == 1.0


def test_all_entrypoints_default_to_strict_spatial_policy():
    rigid = build_rigid_parser().parse_args([
        "--gt_sample_dir", "gt",
        "--pred_video", "pred.mp4",
        "--output_dir", "out",
    ])
    softbody = build_softbody_parser().parse_args([
        "--gt_sample_dir", "gt",
        "--pred_video", "pred.mp4",
        "--output_dir", "out",
    ])
    fluid = build_fluid_parser().parse_args([
        "--gt_sample_dir", "gt",
        "--pred_video", "pred.mp4",
        "--output_dir", "out",
    ])
    preparation = build_fluid_prepare_parser().parse_args([
        "--gt_sample_dir", "gt",
        "--pred_video", "pred.mp4",
        "--output_dir", "out",
        "--sam2_checkpoint", "sam2.pt",
    ])
    assert {
        rigid.spatial_policy,
        softbody.spatial_policy,
        fluid.spatial_policy,
        preparation.spatial_policy,
    } == {"strict"}
    assert rigid.pred_depth_space == "source_video"
    assert rigid.pred_tracks_space == "gt_aligned"


def test_mask_and_inverse_prompt_use_pixel_centers_not_top_left_samples():
    # At 6 -> 4, target centers map to source coordinates .25, 1.75,
    # 3.25, 4.75, whose nearest centers have indices [0, 2, 3, 5].
    # The old implementation instead chose [0, 1, 3, 4].
    mask = np.zeros((6, 6), dtype=bool)
    mask[2, 2] = True
    mask[5, 5] = True
    expected = np.zeros((4, 4), dtype=bool)
    expected[1, 1] = True
    expected[3, 3] = True
    forward = build_spatial_transform(6, 6, 4, 4)
    inverse = build_spatial_transform(4, 4, 6, 6)
    np.testing.assert_array_equal(forward.apply_mask(mask), expected)
    np.testing.assert_array_equal(inverse.apply_target_mask_to_source(mask), expected)


@pytest.mark.parametrize(
    "width,height", [(1280, 720), (1024, 576), (768, 432), (640, 360), (512, 288)],
)
def test_ablation_mask_mapping_matches_analytic_pixel_centers_away_from_ties(width, height):
    rng = np.random.default_rng(7)
    source = rng.integers(0, 2, (height, width), dtype=np.uint8).astype(bool)
    transform = build_spatial_transform(width, height, 1920, 1080)
    xx, yy = np.arange(1920), np.arange(1080)
    xi = ((2 * xx + 1) * width) // (2 * 1920)
    yi = ((2 * yy + 1) * height) // (2 * 1080)
    expected = source[yi[:, None], xi[None, :]]
    # Either adjacent pixel is a legitimate nearest neighbor at an exact tie.
    valid_x = ((2 * xx + 1) * width) % (2 * 1920) != 0
    valid_y = ((2 * yy + 1) * height) % (2 * 1080) != 0
    valid = valid_y[:, None] & valid_x[None, :]
    np.testing.assert_array_equal(transform.apply_mask(source)[valid], expected[valid])


def test_legacy_native_mask_package_geometry_remains_accepted():
    transform = build_spatial_transform(6, 6, 4, 4)
    old = transform.to_dict()
    old["format"] = "world_model_spatial_transform_v1"
    old["interpolation"]["mask"] = "nearest"
    # Validator accepts native masks and retains preparation provenance.
    validate_spatial_transform_metadata(old, transform, context="legacy native masks")
