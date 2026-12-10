import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import load_gt_masks, load_gt_sample


def test_blender_softbody_pass_layout_is_loaded_without_copying(tmp_path):
    sample_dir = tmp_path / "hanging_soft_rope_0001"
    mask_dir = sample_dir / "frames" / "mask"
    manifest_dir = sample_dir / "render_assets"
    mask_dir.mkdir(parents=True)
    manifest_dir.mkdir()

    for frame_idx in range(2):
        segmentation = np.zeros((8, 12), dtype=np.uint8)
        segmentation[2:6, 3 + frame_idx:7 + frame_idx] = 1
        segmentation[1:7, 9] = 2
        assert cv2.imwrite(
            str(mask_dir / f"frame_{frame_idx:04d}.png"), segmentation
        )

    manifest = {
        "resolution": [12, 8],
        "frame_rate": 24,
        "fluid": None,
        "soft_mesh_label": "rope",
        "mask_ids": {
            "0": "background",
            "1": "rope",
            "2": "support_pole",
        },
        "pass_outputs": {"mask": {"format": "PNG"}},
        "frames": [
            {"frame_index": 0, "mask_path": "frames/mask/frame_0000.png"},
            {"frame_index": 1, "mask_path": "frames/mask/frame_0001.png"},
        ],
    }
    (manifest_dir / "blender_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    sample = load_gt_sample(sample_dir)
    assert sample.fps == 24.0
    assert (sample.width, sample.height, sample.num_frames) == (12, 8, 2)
    assert sample.metadata["source_metadata_format"] == "blender_softbody_passes"
    assert sample.objects == [{
        "obj_id": 1,
        "name": "rope",
        "segmentation_id": 1,
        "source_type": "soft_mesh",
    }]

    masks = load_gt_masks(sample, obj_id=1)
    assert len(masks) == 2
    assert masks[0].sum() == 16
    assert masks[1].sum() == 16
    assert masks[0][2, 3]
    assert masks[1][2, 4]
