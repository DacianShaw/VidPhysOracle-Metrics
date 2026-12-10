import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_fluid import build_parser as build_fluid_parser, evaluate as evaluate_fluid
from evaluate_rigidbench import build_parser as build_rigid_parser, evaluate as evaluate_rigid
from evaluate_softbody import build_parser as build_softbody_parser, evaluate as evaluate_softbody
from io_utils import frame_name, object_mask_dir, write_mask, write_rgb
from spatial_align import build_spatial_transform


def _make_spatial_fixture(root: Path):
    gt_dir = root / "gt"
    pred_masks_dir = root / "pred_masks"
    (gt_dir / "rgb").mkdir(parents=True)
    object_mask_dir(gt_dir / "masks", 1).mkdir(parents=True)
    object_mask_dir(pred_masks_dir, 1).mkdir(parents=True)

    metadata = {
        "fps": 10.0,
        "width": 100,
        "height": 100,
        "num_frames": 2,
        "objects": [{"obj_id": 1, "name": "object"}],
    }
    (gt_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    transform = build_spatial_transform(100, 50, 100, 100, policy="letterbox")
    pred_video = root / "prediction.mp4"
    writer = cv2.VideoWriter(
        str(pred_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (100, 50),
    )
    assert writer.isOpened()
    for frame_idx in range(2):
        native_mask = np.zeros((50, 100), dtype=bool)
        native_mask[15:35, 40 + frame_idx:60 + frame_idx] = True
        gt_mask = transform.apply_mask(native_mask)
        native_rgb = np.zeros((50, 100, 3), dtype=np.uint8)
        native_rgb[native_mask] = (255, 255, 255)
        writer.write(native_rgb[:, :, ::-1])
        write_rgb(gt_dir / "rgb" / frame_name(frame_idx), transform.apply_rgb(native_rgb))
        write_mask(
            object_mask_dir(gt_dir / "masks", 1) / frame_name(frame_idx),
            gt_mask,
        )
        write_mask(
            object_mask_dir(pred_masks_dir, 1) / frame_name(frame_idx),
            native_mask,
        )
    writer.release()
    return gt_dir, pred_video, pred_masks_dir


def test_all_evaluators_use_same_letterbox_mapping(tmp_path):
    gt_dir, pred_video, pred_masks_dir = _make_spatial_fixture(tmp_path)

    rigid_args = build_rigid_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "rigid_out"),
        "--metrics", "mask",
        "--spatial_policy", "letterbox",
    ])
    softbody_args = build_softbody_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "soft_out"),
        "--metric_mode", "minimal",
        "--rollout_start_frame", "0",
        "--spatial_policy", "letterbox",
    ])
    fluid_args = build_fluid_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "fluid_out"),
        "--metric_mode", "minimal",
        "--rollout_start_frame", "0",
        "--spatial_policy", "letterbox",
    ])

    rigid = evaluate_rigid(rigid_args)
    softbody = evaluate_softbody(softbody_args)
    fluid = evaluate_fluid(fluid_args)

    assert rigid["iou"] == 1.0
    assert softbody["raw_iou_rollout_mean"] == 1.0
    assert softbody["protocol"] == "softbody_2d_mask_v3"
    assert softbody["objects"][0]["pred_obj_id"] == 1
    assert fluid["raw_iou_rollout_mean"] == 1.0
    assert fluid["protocol"] == "fluid_2d_mask_v5"
    assert fluid["boundary_iou_d005h_rollout_mean"] == 1.0
    assert fluid["boundary_iou_d010h_rollout_mean"] == 1.0
    assert fluid["occupancy_fss_s02h_rollout_mean"] == 1.0
    assert fluid["occupancy_fss_s10h_rollout_mean"] == 1.0
    assert fluid["temporal_change_fss_s02h_rollout_mean"] == 1.0
    assert fluid["temporal_change_fss_s10h_rollout_mean"] == 1.0
    assert "centroid_trajectory_error_h_mean" not in fluid
    for output_name, summary in [
        ("rigid_out", rigid),
        ("soft_out", softbody),
        ("fluid_out", fluid),
    ]:
        assert summary["preprocessing_protocol"] == "spatial_transform_v2"
        assert summary["spatial_transform"]["mode"] == "letterbox"
        assert summary["spatial_transform"]["valid_target_fraction"] == 0.5
        assert (tmp_path / output_name / "spatial_transform.json").exists()
        assert (tmp_path / output_name / "spatial_valid_region.png").exists()


def test_fluid_evaluator_uses_prediction_observations_for_temporal_fss(tmp_path):
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    metadata = {
        "fps": 12, "width": 96, "height": 64, "num_frames": 4,
        "objects": [{"obj_id": 1, "name": "fluid"}],
    }
    (gt_dir / "metadata.json").write_text(json.dumps(metadata))
    gt_mask_dir = object_mask_dir(gt_dir / "masks", 1)
    pred_mask_dir = object_mask_dir(tmp_path / "prediction_masks", 1)
    gt_mask_dir.mkdir(parents=True)
    pred_mask_dir.mkdir(parents=True)
    masks = []
    for frame_idx in range(4):
        mask = np.zeros((64, 96), dtype=bool)
        mask[20:40, 20 + 4 * frame_idx:40 + 4 * frame_idx] = True
        masks.append(mask)
        write_mask(gt_mask_dir / frame_name(frame_idx), mask)

    video = tmp_path / "prediction.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (96, 64))
    assert writer.isOpened()
    # 12 fps GT aligned to 8 fps prediction maps to indices [0, 1, 1, 2].
    # Match GT at new-observation frames 0, 1, 3; frame 2 repeats prediction 1.
    for pred_idx, gt_idx in enumerate((0, 1, 3)):
        write_mask(pred_mask_dir / frame_name(pred_idx), masks[gt_idx])
        writer.write(np.repeat((masks[gt_idx] * 255).astype(np.uint8)[..., None], 3, axis=2))
    writer.release()
    args = build_fluid_parser().parse_args([
        "--gt_sample_dir", str(gt_dir), "--pred_video", str(video),
        "--generated_masks_dir", str(pred_mask_dir.parent),
        "--output_dir", str(tmp_path / "output"), "--fluid_kind", "liquid",
        "--metric_mode", "minimal",
    ])
    result = evaluate_fluid(args)
    assert result["evaluated_frames"] == 4
    assert result["protocol"] == "fluid_2d_mask_v5"
    assert result["pred_new_observation_frame_count"] == 3
    assert result["temporal_change_intervals"] == "matched_prediction_observations"
    actor = result["objects"][0]
    assert actor["temporal_change_repeated_observation_count"] == 1
    assert actor["temporal_change_evaluable_transition_count"] == 2
    for scale in ("s02h", "s10h"):
        assert result[f"temporal_change_fss_{scale}_rollout_mean"] == 1.0
        assert result[f"temporal_change_fss_{scale}_reference_clock_rollout_mean"] < 1.0


def test_evaluator_strict_policy_fails_before_scoring_mismatched_aspect(tmp_path):
    gt_dir, pred_video, pred_masks_dir = _make_spatial_fixture(tmp_path)
    args = build_softbody_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "strict_out"),
    ])
    with pytest.raises(ValueError, match="aspect ratios differ"):
        evaluate_softbody(args)


def test_softbody_rejects_incomplete_generated_mask_sequence(tmp_path):
    gt_dir, pred_video, pred_masks_dir = _make_spatial_fixture(tmp_path)
    (pred_masks_dir / "obj_0001" / "000001.png").unlink()
    args = build_softbody_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "soft_out"),
        "--metric_mode", "minimal",
        "--rollout_start_frame", "0",
        "--spatial_policy", "letterbox",
    ])
    with pytest.raises(FileNotFoundError, match="one PNG for every object/frame"):
        evaluate_softbody(args)


def test_rigid_rejects_incomplete_generated_mask_sequence(tmp_path):
    gt_dir, pred_video, pred_masks_dir = _make_spatial_fixture(tmp_path)
    (pred_masks_dir / "obj_0001" / "000001.png").unlink()
    args = build_rigid_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "rigid_out"),
        "--metrics", "mask",
        "--spatial_policy", "letterbox",
    ])
    with pytest.raises(FileNotFoundError, match="one PNG for every object/frame"):
        evaluate_rigid(args)


def test_softbody_rejects_incomplete_gt_mask_sequence(tmp_path):
    gt_dir, pred_video, pred_masks_dir = _make_spatial_fixture(tmp_path)
    (gt_dir / "masks" / "obj_0001" / "000001.png").unlink()
    args = build_softbody_parser().parse_args([
        "--gt_sample_dir", str(gt_dir),
        "--pred_video", str(pred_video),
        "--generated_masks_dir", str(pred_masks_dir),
        "--output_dir", str(tmp_path / "soft_out"),
        "--metric_mode", "minimal",
        "--rollout_start_frame", "0",
        "--spatial_policy", "letterbox",
    ])
    with pytest.raises(FileNotFoundError, match="one PNG for every object/frame"):
        evaluate_softbody(args)
