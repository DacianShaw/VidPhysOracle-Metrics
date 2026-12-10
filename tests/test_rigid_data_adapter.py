import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import load_gt_masks, load_gt_rgb_paths, load_gt_sample


def test_scene_dsl_frame_count_comes_from_render_metadata(tmp_path):
    sample_dir = tmp_path / "scene_0001"
    (sample_dir / "depth").mkdir(parents=True)
    (sample_dir / "segmentation").mkdir()

    # Sparse pass files must not shrink the declared three-frame rollout.
    (sample_dir / "depth" / "depth_0000.tiff").write_bytes(b"placeholder")
    for frame_idx in range(2):
        (sample_dir / "segmentation" / f"segmentation_{frame_idx:04d}.tiff").write_bytes(
            b"placeholder"
        )

    metadata = {
        "render": {
            "resolution": [12, 8],
            "frame_end": 3,
            "frame_rate": 24,
        },
        "camera": {
            "intrinsics_matrix": [
                [10.0, 0.0, 6.0],
                [0.0, 10.0, 4.0],
                [0.0, 0.0, 1.0],
            ],
            "extrinsics_matrix": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        "entity": {"bodies": []},
        "objects": [],
    }
    (sample_dir / "scene_0001.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    assert load_gt_sample(sample_dir).num_frames == 3


def test_blender_rigid_manifest_ignores_null_fluid_and_placeholder_soft_label(tmp_path):
    assets = tmp_path / "render_assets"
    assets.mkdir()
    for pass_name in ("mask", "rgb"):
        (tmp_path / "frames" / pass_name).mkdir(parents=True)
    for index in range(2):
        labels = np.full((8, 12), 9, dtype=np.uint8)
        labels[1:3, 1:4] = 2
        labels[4:7, 6:10] = 5
        cv2.imwrite(str(tmp_path / "frames/mask" / f"frame_{index:04d}.png"), labels)
        cv2.imwrite(str(tmp_path / "frames/rgb" / f"frame_{index:04d}.png"), np.zeros((8, 12, 3), dtype=np.uint8))
    manifest = {
        "resolution": [12, 8], "fps": 24, "fluid": None,
        "soft_mesh_label": "unused_soft_block",
        "mask_ids": {"0": "background", "2": "domino_a", "5": "domino_b", "9": "ground_plane"},
        "pass_outputs": {"mask": {"format": "PNG"}},
        "frames": [
            {"frame_index": index, "soft_mesh_path": None, "dynamic_meshes": [
                {"label": "domino_b", "mesh_path": "unavailable.obj"},
                {"label": "domino_a", "mesh_path": "unavailable.obj"},
            ]}
            for index in range(2)
        ],
    }
    (assets / "blender_manifest.json").write_text(json.dumps(manifest))
    for name in ("runtime_scene.json", "template.json"):
        (tmp_path / name).write_text("{}")

    sample = load_gt_sample(tmp_path)
    assert sample.metadata["source_metadata_format"] == "blender_rigid_passes"
    assert (sample.width, sample.height, sample.num_frames, sample.fps) == (12, 8, 2, 24)
    assert [(obj["obj_id"], obj["name"]) for obj in sample.objects] == [(2, "domino_a"), (5, "domino_b")]
    assert len(load_gt_rgb_paths(sample)) == 2
    assert [mask.sum() for mask in load_gt_masks(sample, 2, require_complete=True)] == [6, 6]
    assert [mask.sum() for mask in load_gt_masks(sample, 5, require_complete=True)] == [12, 12]

    # A missing ID must fail rather than silently drop a moving object.
    del manifest["mask_ids"]["5"]
    (assets / "blender_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="domino_b"):
        load_gt_sample(tmp_path)
