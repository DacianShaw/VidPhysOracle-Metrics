import itertools
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_rigidbench import build_parser, evaluate
from io_utils import frame_name, object_mask_dir, write_mask, write_rgb
from metrics_point import fixed_support_point_skill, sample_mask_points
from metrics_rigid import rigid_total_score


def test_missing_evidence_cannot_raise_fixed_support_skill():
    errors = np.array([0., .02, .1, .3, .7, 1.])
    for bits in itertools.product((False, True), repeat=len(errors)):
        mask = np.array(bits)
        current = np.where(mask, errors, np.nan)
        before = fixed_support_point_skill(current, len(errors) + 3)
        for index in np.flatnonzero(mask):
            after = current.copy()
            after[index] = np.nan
            assert fixed_support_point_skill(after, len(errors) + 3) <= before


def test_fixed_support_distinguishes_no_reference_from_missing_predictions():
    assert math.isnan(fixed_support_point_skill(np.full((0, 3), np.nan), 0))
    assert fixed_support_point_skill(np.full((2, 3), np.nan), 6) == 0
    assert fixed_support_point_skill(np.array([0., .1, np.nan]), 4) == .375


@pytest.mark.parametrize("errors,count,half", [
    ([0.], 0, .1), ([0.], -1, .1), ([0.], 1.5, .1), ([0.], True, .1),
    ([-.1], 1, .1), ([np.inf], 1, .1), ([0.], 1, 0), ([0.], 1, np.nan),
])
def test_fixed_support_rejects_inconsistent_support(errors, count, half):
    with pytest.raises(ValueError):
        fixed_support_point_skill(errors, count, half_skill_error=half)


def test_point_skill_is_an_integrated_threshold_success_probability():
    # Exact integral under an exponential threshold distribution. Splitting
    # the integration intervals at the errors gives an independent PCK view.
    errors = np.array([0., .1, .4])
    rate = math.log(2.) / .1
    integral = 0.
    boundaries = [0., .1, .4, math.inf]
    for low, high in zip(boundaries[:-1], boundaries[1:]):
        accuracy = np.count_nonzero(errors <= low) / 5
        integral += accuracy * (math.exp(-rate * low) - math.exp(-rate * high))
    assert fixed_support_point_skill(errors, 5) == pytest.approx(integral)


def _fixture(root):
    gt = root / "gt"
    mask_dir = root / "masks"
    tracks = root / "tracks"
    for folder in (gt / "rgb", gt / "depth", object_mask_dir(gt / "masks", 1),
                   object_mask_dir(mask_dir, 1), tracks):
        folder.mkdir(parents=True)
    identity = {"R": np.eye(3).tolist(), "t": [0., 0., 0.]}
    metadata = {"fps": 10., "height": 64, "width": 64, "num_frames": 3,
                "objects": [{"obj_id": 1, "name": "block"}],
                "camera_intrinsics": {"fx": 40., "fy": 40., "cx": 32., "cy": 32.},
                "camera_extrinsics": identity, "object_poses": {"1": [identity] * 3}}
    (gt / "metadata.json").write_text(json.dumps(metadata))
    mask = np.zeros((64, 64), bool)
    mask[8:40, 8:40] = True
    rgb = np.full((64, 64, 3), 100, np.uint8)
    rgb[mask] = 220
    video = root / "prediction.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10., (64, 64))
    assert writer.isOpened()
    for frame in range(3):
        write_rgb(gt / "rgb" / frame_name(frame), rgb)
        write_mask(object_mask_dir(gt / "masks", 1) / frame_name(frame), mask)
        write_mask(object_mask_dir(mask_dir, 1) / frame_name(frame), mask)
        np.save(gt / "depth" / (f"{frame:06d}.npy"), np.ones((64, 64), np.float32))
        writer.write(rgb[..., ::-1])
    writer.release()
    query = sample_mask_points(mask, 2)
    pred = np.repeat(query[:, None, :], 3, axis=1).astype(np.float32)
    pred[1, 1:, 0] += 20
    np.save(tracks / "obj_0001.npy", pred)
    return gt, video, mask_dir, tracks


def test_evaluator_exports_fixed_support_skill_without_changing_legacy_total(tmp_path):
    gt, video, masks, tracks = _fixture(tmp_path)
    summaries = {}
    for label, hide in (("all", []), ("bad_hidden", [1]), ("all_hidden", [0, 1])):
        visible = np.ones((2, 3), bool)
        visible[hide, 1:] = False
        np.save(tracks / "obj_0001_visibility.npy", visible)
        args = build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(video),
            "--generated_masks_dir", str(masks), "--pred_tracks_dir", str(tracks),
            "--output_dir", str(tmp_path / label), "--metrics", "mask", "ate", "--ate_points", "2", "--legacy_totals",
        ])
        summary = evaluate(args)
        summaries[label] = summary
        saved = json.loads((tmp_path / label / "sample_metrics.json").read_text())
        assert saved["ate_fixed_support_skill_protocol"]["name"] == "point_fixed_support_exp_v1"
        assert saved["objects"][0]["ate_fixed_support_skill_rollout"] == pytest.approx(summary["ate_fixed_support_skill_rollout"])
        assert summary["rigid_total_score_protocol"]["name"] == "rigid_2d_total_v1"
        assert summary["rigid_total_score"] == rigid_total_score(summary)["rigid_total_score"]
        assert summary["ate_rollout_gt_visible_pairs"] == 4
    expected = (1 + 2 ** (-(20 / 64) / .1)) / 2
    assert summaries["all"]["ate_fixed_support_skill_rollout"] == pytest.approx(expected)
    assert summaries["all"]["ate_fixed_support_skill"] == pytest.approx((2 + 4 * expected) / 6)
    assert summaries["bad_hidden"]["ate_fixed_support_skill_rollout"] == pytest.approx(.5)
    assert summaries["all_hidden"]["ate_fixed_support_skill_rollout"] == 0.
    assert summaries["all_hidden"]["ate_fixed_support_skill"] == pytest.approx(1 / 3)
    assert summaries["bad_hidden"]["rigid_point_trajectory_score"] > summaries["all"]["rigid_point_trajectory_score"]
    assert summaries["bad_hidden"]["ate_fixed_support_skill_rollout"] < summaries["all"]["ate_fixed_support_skill_rollout"]


def test_fixed_support_output_requires_complete_reference_duration(tmp_path):
    gt, video, masks, tracks = _fixture(tmp_path)
    source = cv2.VideoCapture(str(video))
    short_video = tmp_path / "short.mp4"
    writer = cv2.VideoWriter(str(short_video), cv2.VideoWriter_fourcc(*"mp4v"), 10., (64, 64))
    assert writer.isOpened()
    for _ in range(2):
        ok, frame = source.read()
        assert ok
        writer.write(frame)
    source.release()
    writer.release()
    args = build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(short_video),
        "--generated_masks_dir", str(masks), "--pred_tracks_dir", str(tracks),
        "--output_dir", str(tmp_path / "short_out"), "--metrics", "mask", "ate", "--ate_points", "2", "--legacy_totals",
    ])
    summary = evaluate(args)
    assert summary["rigid_total_score_valid"]  # Preserve the v1 overlap protocol.
    assert not summary["ate_fixed_support_full_reference_coverage"]
    for field in ("ate_fixed_support_skill", "ate_fixed_support_skill_rollout"):
        assert math.isnan(summary[field])
        assert math.isnan(summary["objects"][0][field])
    saved = json.loads((tmp_path / "short_out" / "sample_metrics.json").read_text())
    assert saved["ate_fixed_support_skill_rollout"] is None
