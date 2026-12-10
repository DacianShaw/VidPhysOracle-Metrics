"""ATE can be evaluated independently and combined with cached mask scores."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import evaluate_dataset
import evaluate_rigidbench as rigid
from io_utils import frame_name, object_mask_dir, read_mask, write_mask
from metrics_point import sample_mask_points
from metrics_rigid import rigid_total_score
from test_point_support import _fixture


MASK_KEYS = {
    "iou", "l2", "dist", "chamfer", "iou_rollout_mean",
    "centroid_l2_h_rollout_mean", "chamfer_h_rollout_mean",
    "mask_pair_coverage", "mask_pair_coverage_rollout",
}


def _forbid_prediction_masks(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("ATE-only evaluation entered the prediction-mask pipeline")

    for name in (
        "track_with_sam2", "_load_generated_masks_from_dir", "_save_aligned_masks",
        "compute_rigid_mask_metrics", "_save_mask_qc",
    ):
        monkeypatch.setattr(rigid, name, unexpected)


def _assert_ate_only_exports(output):
    summary = json.loads((output / "sample_metrics.json").read_text())
    assert summary["metrics_requested"] == ["ate"]
    assert not MASK_KEYS.intersection(summary)
    assert not any(key.startswith("rigid_") for key in summary)
    assert "ate_h_rollout_mean" in summary
    assert "ate_visibility_coverage_rollout" in summary
    for obj in summary["objects"]:
        assert not MASK_KEYS.intersection(obj)
        assert "ate_h_rollout_mean" in obj
        assert "ate_visibility_coverage_rollout" in obj
    for name in ("per_frame_metrics.csv", "per_object_metrics.csv"):
        with (output / name).open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert not MASK_KEYS.intersection(reader.fieldnames)
            assert "ate" in reader.fieldnames
            assert list(reader)
    assert not (output / "generated_masks").exists()
    assert not (output / "generated_masks_raw").exists()
    assert not (output / "visualizations" / "mask_qc.png").exists()
    return summary


@pytest.mark.parametrize("hidden", [[], [1], [0, 1]])
def test_separate_ate_recombines_to_joint_total(tmp_path, monkeypatch, hidden):
    gt, video, masks, tracks = _fixture(tmp_path)
    # Nontrivial mask coverage must survive the later ATE-only run.
    write_mask(object_mask_dir(masks, 1) / frame_name(2), np.zeros((64, 64), bool))
    visibility = np.ones((2, 3), bool)
    visibility[hidden, 1:] = False
    np.save(tracks / "obj_0001_visibility.npy", visibility)
    common = [
        "--gt_sample_dir", str(gt), "--pred_video", str(video),
        "--pred_tracks_dir", str(tracks), "--ate_points", "2",
    ]
    for name, groups in (("mask", ["mask"]), ("joint", ["mask", "ate"])):
        rigid.evaluate(rigid.build_parser().parse_args([
            *common, "--generated_masks_dir", str(masks),
            "--output_dir", str(tmp_path / name), "--metrics", *groups,
        ]))
    cached = json.loads((tmp_path / "mask" / "sample_metrics.json").read_text())
    joint = json.loads((tmp_path / "joint" / "sample_metrics.json").read_text())
    assert cached["mask_pair_coverage_rollout"] == .5

    _forbid_prediction_masks(monkeypatch)
    output = tmp_path / "ate"
    rigid.evaluate(rigid.build_parser().parse_args([
        *common, "--output_dir", str(output), "--metrics", "ate",
        # Even a leftover mask argument must not activate mask evaluation.
        "--generated_masks_dir", str(tmp_path / "nonexistent_masks"),
    ]))
    separate = _assert_ate_only_exports(output)
    for key, value in separate.items():
        if key.startswith("ate"):
            assert value == joint[key], key
    for independent_obj, joint_obj in zip(separate["objects"], joint["objects"]):
        for key, value in independent_obj.items():
            if key.startswith("ate"):
                assert value == joint_obj[key], key

    merged = dict(cached)
    merged.update({key: value for key, value in separate.items() if key.startswith("ate")})
    # JSON null denotes unavailable ATE when all predictions are hidden.
    # The total's existing zero-coverage rule still yields a valid point term.
    if merged["ate_h_rollout_mean"] is None:
        merged["ate_h_rollout_mean"] = float("nan")
    scores = rigid_total_score(merged)
    assert scores["rigid_total_score_valid"] == joint["rigid_total_score_valid"]
    assert scores["rigid_total_score"] == pytest.approx(joint["rigid_total_score"])


def test_ate_only_runs_point_tracker_without_sam2(tmp_path, monkeypatch):
    gt, video, _, tracks = _fixture(tmp_path)
    expected_tracks = np.load(tracks / "obj_0001.npy")
    calls = []

    def track(frame_paths, queries, checkpoint=None):
        calls.append(len(frame_paths))
        np.testing.assert_array_equal(queries, expected_tracks[:, 0])
        return expected_tracks.copy(), np.ones((2, 3), bool)

    _forbid_prediction_masks(monkeypatch)
    monkeypatch.setattr(rigid, "run_cotracker_on_frames", track)
    output = tmp_path / "ate_tracked"
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(video),
        "--output_dir", str(output), "--metrics", "ate", "--ate_points", "2",
    ]))
    summary = _assert_ate_only_exports(output)
    assert calls == [3]
    assert summary["ate_h_rollout_mean"] == pytest.approx(10 / 64)
    assert summary["ate_visibility_coverage_rollout"] == 1
    assert (output / "pred_tracks" / "obj_0001.npy").exists()


def test_batch_ate_only_needs_no_prediction_masks(tmp_path, monkeypatch):
    gt, video, _, tracks = _fixture(tmp_path)
    queries = sample_mask_points(read_mask(object_mask_dir(gt / "masks", 1) / frame_name(0)))
    predicted = np.repeat(queries[:, None, :], 3, axis=1).astype(np.float32)
    predicted[:, 1:, 0] += 1
    np.save(tracks / "obj_0001.npy", predicted)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "name": "case", "gt_sample_dir": str(gt), "pred_video": str(video),
        "pred_tracks_dir": str(tracks),
    }]))
    output = tmp_path / "batch"
    _forbid_prediction_masks(monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "evaluate_dataset.py", "--manifest", str(manifest),
        "--output_dir", str(output), "--metrics", "ate",
    ])
    evaluate_dataset.main()
    sample = _assert_ate_only_exports(output / "case")
    dataset = json.loads((output / "dataset_summary.json").read_text())
    assert dataset[0]["ate_h_rollout_mean"] == pytest.approx(1 / 64)
    assert dataset[0]["ate_h_rollout_mean"] == sample["ate_h_rollout_mean"]
    with (output / "dataset_summary.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert not MASK_KEYS.intersection(reader.fieldnames)
        assert "rigid_total_score" not in reader.fieldnames
        assert float(next(reader)["ate_h_rollout_mean"]) == pytest.approx(1 / 64)


def test_pred_tracks_fps_validation_and_letterbox_visibility_exclusion(tmp_path, monkeypatch):
    gt, video, _, tracks = _fixture(tmp_path)
    # Zero FPS override must fail instead of falling back silently.
    with pytest.raises(ValueError, match="--pred_tracks_fps"):
        rigid.evaluate(rigid.build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(video),
            "--pred_tracks_dir", str(tracks), "--output_dir", str(tmp_path / "bad_fps"),
            "--metrics", "ate", "--ate_points", "2", "--pred_tracks_fps", "0",
        ]))

    # Freshly computed CoTracker tracks always use the video's FPS, not a stale --pred_tracks_fps.
    queries = sample_mask_points(read_mask(object_mask_dir(gt / "masks", 1) / frame_name(0)), k=2)
    expected = np.repeat(queries[:, None, :], 3, axis=1).astype(np.float32)
    monkeypatch.setattr(rigid, "run_cotracker_on_frames", lambda *a, **kw: (expected.copy(), np.ones((2, 3), bool)))
    auto = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(video),
        "--output_dir", str(tmp_path / "auto_fps"),
        "--metrics", "ate", "--ate_points", "2", "--pred_tracks_fps", "99",
    ]))
    assert auto["pred_tracks_fps"] == pytest.approx(10.0)

    # Points landing inside letterbox padding must be treated as invisible.
    wide_video = tmp_path / "wide.avi"
    import cv2
    writer = cv2.VideoWriter(str(wide_video), cv2.VideoWriter_fourcc(*"FFV1"), 12, (96, 32))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((32, 96, 3), dtype=np.uint8))
    writer.release()
    padded_tracks = np.repeat(queries[:, None, :], 3, axis=1).astype(np.float32)
    padded_tracks[:, 1:, 1] = 2.0  # y=2 is inside top letterbox padding on 96x64 canvas
    pad_dir = tmp_path / "pad_tracks"
    pad_dir.mkdir()
    np.save(pad_dir / "obj_0001.npy", padded_tracks)
    letterbox_out = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(wide_video),
        "--pred_tracks_dir", str(pad_dir), "--output_dir", str(tmp_path / "letterbox_ate"),
        "--metrics", "ate", "--ate_points", "2", "--spatial_policy", "letterbox",
    ]))
    assert letterbox_out["ate_rollout_valid_pairs"] == 0
    assert letterbox_out["ate_visibility_coverage_rollout"] == 0.0


def test_io_utils_rejects_invalid_gt_fps_and_wrong_mask_dimensions(tmp_path):
    from io_utils import load_gt_masks, load_gt_sample

    bad_gt = tmp_path / "bad_gt"
    bad_gt.mkdir()
    (bad_gt / "metadata.json").write_text(json.dumps({
        "fps": 0, "width": 32, "height": 32, "num_frames": 2, "objects": [],
    }))
    with pytest.raises(ValueError, match="fps"):
        load_gt_sample(bad_gt)

    wrong_mask = tmp_path / "wrong_mask"
    (wrong_mask / "masks" / "obj_0001").mkdir(parents=True)
    (wrong_mask / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 1,
        "objects": [{"obj_id": 1, "name": "box"}],
    }))
    import cv2
    assert cv2.imwrite(str(wrong_mask / "masks" / "obj_0001" / "000000.png"), np.zeros((16, 16), dtype=np.uint8))
    sample = load_gt_sample(wrong_mask)
    with pytest.raises(ValueError, match="dimensions"):
        load_gt_masks(sample, 1, 1, require_complete=False)


def test_letterbox_crossing_actor_preserves_ate_query_correspondence(tmp_path):
    import cv2

    gt = tmp_path / "gt_cross"
    (gt / "masks" / "obj_0001").mkdir(parents=True)
    (gt / "depth").mkdir()
    pose = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    (gt / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 64, "height": 64, "num_frames": 3,
        "objects": [{"obj_id": 1, "name": "tall_box"}],
        "camera_intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 32.0},
        "camera_extrinsics": pose,
        "object_poses": {"1": [pose, pose, pose]},
    }))
    # Actor spans y=4..59, crossing the top/bottom letterbox border of a 64x32 video (valid y=16..47).
    full_mask = np.zeros((64, 64), dtype=bool)
    full_mask[4:60, 20:44] = True
    for idx in range(3):
        write_mask(object_mask_dir(gt / "masks", 1) / frame_name(idx), full_mask)
        np.save(gt / "depth" / f"{idx:06d}.npy", np.full((64, 64), 2.0, dtype=np.float32))

    queries = sample_mask_points(full_mask, k=4)
    ideal_tracks = np.repeat(queries[:, None, :], 3, axis=1).astype(np.float32)
    tracks_dir = tmp_path / "ideal_tracks"
    tracks_dir.mkdir()
    np.save(tracks_dir / "obj_0001.npy", ideal_tracks)

    wide_video = tmp_path / "wide.avi"
    writer = cv2.VideoWriter(str(wide_video), cv2.VideoWriter_fourcc(*"FFV1"), 12, (64, 32))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((32, 64, 3), dtype=np.uint8))
    writer.release()

    result = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(wide_video),
        "--pred_tracks_dir", str(tracks_dir), "--output_dir", str(tmp_path / "out_cross"),
        "--metrics", "ate", "--ate_points", "4", "--spatial_policy", "letterbox",
    ]))
    assert result["ate_valid_pairs"] > 0
    assert result["ate"] == pytest.approx(0.0, abs=1e-6)
    assert result["ate_h_rollout_mean"] == pytest.approx(0.0, abs=1e-6)
    assert result["ate_visibility_coverage"] == pytest.approx(1.0)


def test_invalid_initial_depth_and_shared_edge_visibility_rules(tmp_path):
    from metrics_point import (
        gt_point_trajectory_with_depth,
        gt_track_visibility,
        point_in_bounds_pixel_coords,
    )

    pose0 = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    pose1 = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 1.0]}
    metadata = {
        "camera_intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 16.0, "cy": 16.0},
        "camera_extrinsics": pose0,
        "object_poses": {"1": [pose0, pose1]},
    }
    depth0 = np.full((32, 32), 2.0, dtype=np.float32)
    depth0[16, 16] = 0.0  # invalid initial depth at query point
    depth1 = np.full((32, 32), 3.0, dtype=np.float32)
    mask = np.ones((32, 32), dtype=bool)
    tracks, cam_depths = gt_point_trajectory_with_depth(
        np.array([[16.0, 16.0]], dtype=np.float32), depth0, metadata, 1, 2
    )
    vis = gt_track_visibility(tracks, cam_depths, [mask, mask], [depth0, depth1])
    assert vis.tolist() == [[False, False]]

    # Fractional edge coordinates use identical rounding-before-bounds for GT and prediction.
    edge_tracks = np.array([[[-0.25, 10.0], [31.25, 10.0], [-0.6, 10.0], [31.6, 10.0]]], dtype=np.float32)
    edge_depths = np.full((1, 4), 2.0, dtype=np.float32)
    gt_vis = gt_track_visibility(
        edge_tracks, edge_depths, [mask] * 4, [np.full((32, 32), 2.0, dtype=np.float32)] * 4
    )
    pred_in_bounds, _, _ = point_in_bounds_pixel_coords(edge_tracks, 32, 32)
    assert gt_vis.tolist() == [[True, True, False, False]]
    assert pred_in_bounds.tolist() == gt_vis.tolist()


def test_auto_pred_tracks_requires_matching_provenance(tmp_path, monkeypatch):
    gt, video, _, tracks = _fixture(tmp_path)
    expected_tracks = np.load(tracks / "obj_0001.npy")

    # Unversioned pred_tracks next to video or even inside output_dir must NEVER be auto-reused.
    shared_dir = tmp_path / "shared"
    (shared_dir / "pred_tracks").mkdir(parents=True)
    (shared_dir / "a_pred_tracks").mkdir(parents=True)
    vid_copy = shared_dir / "a.avi"
    vid_copy.write_bytes(video.read_bytes())
    np.save(shared_dir / "pred_tracks" / "obj_0001.npy", np.zeros_like(expected_tracks))
    np.save(shared_dir / "a_pred_tracks" / "obj_0001.npy", np.zeros_like(expected_tracks))

    calls = []

    def stub_track(frame_paths, queries, checkpoint=None):
        calls.append(len(queries))
        return expected_tracks.copy(), np.ones((len(queries), len(frame_paths)), dtype=bool)

    monkeypatch.setattr(rigid, "run_cotracker_on_frames", stub_track)
    # First run with output_dir == pred_video.parent ignores unversioned tracks and writes provenance.
    first = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2]
    assert (shared_dir / "pred_tracks" / "provenance.json").is_file()
    assert first["ate_h_rollout_mean"] == pytest.approx(10 / 64)

    # Re-running with the identical video, GT, ate_points, and spatial transform reuses the verified cache
    # and keeps --pred_tracks_fps inactive on auto-reused CoTracker tracks.
    second = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
        "--pred_tracks_fps", "5",
    ]))
    assert calls == [2]
    assert second["pred_tracks_fps"] == pytest.approx(10.0)
    assert second["ate_h_rollout_mean"] == pytest.approx(10 / 64)

    # Tampering with a cached .npy file invalidates provenance.json and forces re-extraction.
    np.save(shared_dir / "pred_tracks" / "obj_0001.npy", np.zeros_like(expected_tracks))
    third = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2]
    assert third["ate_h_rollout_mean"] == pytest.approx(10 / 64)

    # Missing keys or boolean-disguised integer IDs in provenance.json must be rejected.
    prov_path = shared_dir / "pred_tracks" / "provenance.json"
    prov = json.loads(prov_path.read_text())
    prov_no_ckpt = {k: v for k, v in prov.items() if k != "cotracker_checkpoint"}
    prov_path.write_text(json.dumps(prov_no_ckpt))
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2, 2]

    prov = json.loads(prov_path.read_text())
    prov["obj_ids"] = [True]
    prov_path.write_text(json.dumps(prov))
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2, 2, 2]

    # A different video in the same directory must NOT reuse the first video's cached pred_tracks.
    import cv2
    other_vid = shared_dir / "b.avi"
    writer = cv2.VideoWriter(str(other_vid), cv2.VideoWriter_fourcc(*"FFV1"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((64, 64, 3), 200, dtype=np.uint8))
    writer.release()
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(other_vid),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2, 2, 2, 2]

    # Explicit --pred_tracks_dir still accepts unversioned precomputed track directories.
    explicit = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(other_vid),
        "--pred_tracks_dir", str(tracks),
        "--output_dir", str(tmp_path / "out_explicit"), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2, 2, 2, 2]
    assert explicit["ate_h_rollout_mean"] == pytest.approx(10 / 64)

    # A directory named obj_0001.npy must not be treated as a track file and fails before tracking.
    dir_fake = tmp_path / "dir_fake"
    (dir_fake / "obj_0001.npy").mkdir(parents=True)
    assert rigid._has_pred_tracks(dir_fake, [1]) is False
    with pytest.raises(ValueError, match="directory"):
        rigid.evaluate(rigid.build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
            "--pred_tracks_dir", str(dir_fake),
            "--output_dir", str(tmp_path / "out_dir_fake"), "--metrics", "ate", "--ate_points", "2",
        ]))
    assert calls == [2, 2, 2, 2, 2]

    # Once a cache hit is verified, mutating disk files before scoring must not alter the score.
    orig_resolve = rigid._resolve_pred_tracks_with_cache

    def mutate_after_verify(*a, **kw):
        resolved_dir, cache = orig_resolve(*a, **kw)
        assert cache is not None
        np.save(resolved_dir / "obj_0001.npy", np.zeros_like(expected_tracks))
        return resolved_dir, cache

    # Ensure shared_dir has valid provenance for vid_copy first.
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    monkeypatch.setattr(rigid, "_resolve_pred_tracks_with_cache", mutate_after_verify)
    toctou = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(shared_dir), "--metrics", "ate", "--ate_points", "2",
    ]))
    monkeypatch.setattr(rigid, "_resolve_pred_tracks_with_cache", orig_resolve)
    assert toctou["ate_h_rollout_mean"] == pytest.approx(10 / 64)

    # An empty frame-0 actor still saves empty track/visibility files and reuses its cache cleanly.
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(0), np.zeros((64, 64), dtype=bool))
    empty_out = tmp_path / "empty_cache"
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(empty_out), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert (empty_out / "pred_tracks" / "obj_0001.npy").is_file()
    assert (empty_out / "pred_tracks" / "obj_0001_visibility.npy").is_file()
    assert (empty_out / "pred_tracks" / "provenance.json").is_file()
    assert np.load(empty_out / "pred_tracks" / "obj_0001.npy").shape == (0, 3, 2)
    rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(vid_copy),
        "--output_dir", str(empty_out), "--metrics", "ate", "--ate_points", "2",
    ]))
    assert calls == [2, 2, 2, 2, 2, 2]


def test_make_ideal_ate_inputs_requires_complete_masks_and_handles_empty_frame0(tmp_path, monkeypatch):
    import importlib

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    tool = importlib.import_module("make_ideal_ate_inputs")

    gt = tmp_path / "gt_empty0"
    (gt / "masks" / "obj_0001").mkdir(parents=True)
    (gt / "depth").mkdir()
    pose = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    (gt / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 2,
        "objects": [{"obj_id": 1, "name": "box"}],
        "camera_intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 16.0, "cy": 16.0},
        "camera_extrinsics": pose,
        "object_poses": {"1": [pose, pose]},
    }))
    for idx in range(2):
        np.save(gt / "depth" / f"{idx:06d}.npy", np.full((32, 32), 2.0, dtype=np.float32))
    # Missing frame-1 mask must raise instead of silently writing an all-zero disappearance.
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(0), np.zeros((32, 32), dtype=bool))
    monkeypatch.setattr(sys, "argv", [
        "make_ideal_ate_inputs.py", "--gt_sample_dir", str(gt), "--output_dir", str(tmp_path / "out_missing"),
    ])
    with pytest.raises(FileNotFoundError):
        tool.main()

    # Complete empty frame-0 mask emits empty (0, T, 2) tracks and (0, T) visibility.
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(1), np.zeros((32, 32), dtype=bool))
    out_empty = tmp_path / "out_empty"
    monkeypatch.setattr(sys, "argv", [
        "make_ideal_ate_inputs.py", "--gt_sample_dir", str(gt), "--output_dir", str(out_empty),
    ])
    tool.main()
    assert np.load(out_empty / "pred_tracks" / "obj_0001.npy").shape == (0, 2, 2)
    assert np.load(out_empty / "pred_tracks" / "obj_0001_visibility.npy").shape == (0, 2)


@pytest.mark.parametrize("bad_names", [
    ["dup", "dup"],
    ["a", "./a"],
    ["a", "a/sub"],
    ["../escape"],
    ["/tmp/abs_escape"],
])
def test_batch_runners_reject_colliding_or_escaping_sample_names(tmp_path, monkeypatch, bad_names):
    import evaluate_fluid_dataset
    import evaluate_softbody_dataset

    manifest_path = tmp_path / "bad_manifest.json"
    manifest_path.write_text(json.dumps([
        {"name": name, "gt_sample_dir": str(tmp_path / "missing"), "pred_video": str(tmp_path / "missing.mp4")}
        for name in bad_names
    ]))
    for mod_name, mod in (
        ("evaluate_dataset.py", evaluate_dataset),
        ("evaluate_softbody_dataset.py", evaluate_softbody_dataset),
        ("evaluate_fluid_dataset.py", evaluate_fluid_dataset),
    ):
        monkeypatch.setattr(sys, "argv", [
            mod_name, "--manifest", str(manifest_path), "--output_dir", str(tmp_path / "batch_root"),
        ])
        with pytest.raises(ValueError):
            mod.main()


def test_batch_runners_reject_reserved_summary_names(tmp_path, monkeypatch):
    import evaluate_fluid_dataset
    import evaluate_softbody_dataset

    cases = [
        ("evaluate_dataset.py", evaluate_dataset, "dataset_summary.json"),
        ("evaluate_dataset.py", evaluate_dataset, "dataset_summary.json/scene"),
        ("evaluate_softbody_dataset.py", evaluate_softbody_dataset, "dataset_softbody_summary.csv"),
        ("evaluate_fluid_dataset.py", evaluate_fluid_dataset, "dataset_fluid_summary.json/a"),
    ]
    for idx, (mod_name, mod, bad_name) in enumerate(cases):
        manifest_path = tmp_path / f"reserved_{idx}.json"
        manifest_path.write_text(json.dumps([
            {"name": bad_name, "gt_sample_dir": str(tmp_path / "missing"), "pred_video": str(tmp_path / "missing.mp4")}
        ]))
        monkeypatch.setattr(sys, "argv", [
            mod_name, "--manifest", str(manifest_path), "--output_dir", str(tmp_path / f"out_{idx}"),
        ])
        with pytest.raises(ValueError, match="conflicts with batch output"):
            mod.main()


def test_explicit_object_mask_dir_layout_still_requires_complete_gt_masks(tmp_path):
    import cv2
    import evaluate_softbody as soft

    gt = tmp_path / "gt_missing_mask"
    (gt / "masks" / "obj_0001").mkdir(parents=True)
    (gt / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 2,
        "mask_layout": "object_mask_dir",
        "objects": [{"obj_id": 1, "name": "box"}],
    }))
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(0), np.ones((32, 32), dtype=bool))
    # Frame 1 GT mask is intentionally missing.
    pred_masks = tmp_path / "pred_masks"
    for idx in range(2):
        write_mask(object_mask_dir(pred_masks, 1) / frame_name(idx), np.zeros((32, 32), dtype=bool))
    vid = tmp_path / "pred.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"FFV1"), 12, (32, 32))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    with pytest.raises(FileNotFoundError):
        rigid.evaluate(rigid.build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(vid),
            "--generated_masks_dir", str(pred_masks),
            "--metrics", "mask", "--output_dir", str(tmp_path / "out_rigid"),
        ]))
    with pytest.raises(FileNotFoundError):
        soft.evaluate(soft.build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(vid),
            "--generated_masks_dir", str(pred_masks),
            "--output_dir", str(tmp_path / "out_soft"),
        ]))


def test_cotracker_does_not_receive_letterbox_padding_queries_and_checks_shape(tmp_path, monkeypatch):
    import cv2

    gt = tmp_path / "gt_pad_only"
    (gt / "masks" / "obj_0001").mkdir(parents=True)
    (gt / "depth").mkdir()
    pose0 = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    pose1 = {"R": np.eye(3).tolist(), "t": [0.0, -0.8, 0.0]}  # moves actor down into valid region on frame 1
    (gt / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 64, "height": 64, "num_frames": 2,
        "objects": [{"obj_id": 1, "name": "box"}],
        "camera_intrinsics": {"fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 32.0},
        "camera_extrinsics": pose0,
        "object_poses": {"1": [pose0, pose1]},
    }))
    # Frame 0 actor lies strictly inside top letterbox padding (y=2..12 < 16 on 64x64 with 64x32 video).
    m0 = np.zeros((64, 64), dtype=bool)
    m0[2:12, 24:40] = True
    m1 = np.zeros((64, 64), dtype=bool)
    m1[20:44, 24:40] = True
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(0), m0)
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(1), m1)
    for idx in range(2):
        np.save(gt / "depth" / f"{idx:06d}.npy", np.full((64, 64), 2.0, dtype=np.float32))

    wide = tmp_path / "wide.avi"
    writer = cv2.VideoWriter(str(wide), cv2.VideoWriter_fourcc(*"FFV1"), 12, (64, 32))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((32, 64, 3), dtype=np.uint8))
    writer.release()

    called = []
    monkeypatch.setattr(rigid, "run_cotracker_on_frames", lambda *a, **kw: called.append(a))
    out = tmp_path / "out_pad_only"
    result = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt), "--pred_video", str(wide),
        "--output_dir", str(out), "--metrics", "ate",
        "--ate_points", "4", "--spatial_policy", "letterbox",
    ]))
    assert called == []
    assert result["ate_valid_pairs"] == 0
    saved_tracks = np.load(out / "pred_tracks" / "obj_0001.npy")
    assert saved_tracks.shape == (4, 2, 2)
    assert np.all(np.isnan(saved_tracks))

    # Tracker returning wrong track count for observable seeds must fail instead of broadcasting.
    write_mask(object_mask_dir(gt / "masks", 1) / frame_name(0), m1)
    monkeypatch.setattr(
        rigid,
        "run_cotracker_on_frames",
        lambda paths, seeds, checkpoint=None: (
            np.zeros((1, len(paths), 2), dtype=np.float32),
            np.ones((1, len(paths)), dtype=bool),
        ),
    )
    with pytest.raises(RuntimeError, match="CoTracker returned tracks with shape"):
        rigid.evaluate(rigid.build_parser().parse_args([
            "--gt_sample_dir", str(gt), "--pred_video", str(wide),
            "--output_dir", str(tmp_path / "out_bad_shape"), "--metrics", "ate",
            "--ate_points", "4", "--spatial_policy", "letterbox",
        ]))
