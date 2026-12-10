import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import load_gt_masks, load_gt_sample
from io_utils import _metadata_path


def test_fluid_strict_loading_distinguishes_missing_empty_and_wrong_shape(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({
        "fps": 24, "width": 12, "height": 8, "num_frames": 2,
        "objects": [{"obj_id": 1, "name": "smoke"}],
    }))
    masks = tmp_path / "masks" / "obj_0001"
    masks.mkdir(parents=True)
    assert cv2.imwrite(str(masks / "000000.png"), np.zeros((8, 12), dtype=np.uint8))
    sample = load_gt_sample(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_gt_masks(sample, 1, require_complete=True)
    assert cv2.imwrite(str(masks / "000001.png"), np.zeros((8, 12), dtype=np.uint8))
    assert not any(mask.any() for mask in load_gt_masks(sample, 1, require_complete=True))
    assert cv2.imwrite(str(masks / "000001.png"), np.zeros((4, 12), dtype=np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        load_gt_masks(sample, 1, require_complete=True)


def test_blender_fluid_pass_layout_prefers_dedicated_binary_masks(tmp_path):
    sample_dir = tmp_path / "fluid_sample"
    renderer_mask_dir = sample_dir / "frames" / "mask"
    fluid_mask_dir = sample_dir / "frames" / "fluid_mask"
    manifest_dir = sample_dir / "render_assets"
    renderer_mask_dir.mkdir(parents=True)
    fluid_mask_dir.mkdir(parents=True)
    manifest_dir.mkdir()

    for frame_idx in range(2):
        renderer_mask = np.full((8, 12), 2, dtype=np.uint8)
        fluid_mask = np.zeros((8, 12), dtype=np.uint8)
        fluid_mask[2:6, 3 + frame_idx:7 + frame_idx] = 255
        assert cv2.imwrite(
            str(renderer_mask_dir / f"frame_{frame_idx:04d}.png"),
            renderer_mask,
        )
        assert cv2.imwrite(
            str(fluid_mask_dir / f"frame_{frame_idx:04d}.png"),
            fluid_mask,
        )

    manifest = {
        "resolution": [12, 8],
        "frame_rate": 24,
        "soft_mesh_label": "stale_soft_block_placeholder",
        "fluid": {"label": "liquid"},
        "mask_ids": {
            "0": "background",
            "1": "liquid",
            "2": "glass_container",
        },
        "pass_outputs": {"mask": {"format": "PNG"}},
        "frames": [
            {"frame_index": 0, "fluid_particles_path": "render_assets/liquid_0000.ply"},
            {"frame_index": 1, "fluid_particles_path": "render_assets/liquid_0001.ply"},
        ],
    }
    (manifest_dir / "blender_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    # Full renderer exports include several non-evaluator scene JSONs.
    for name in ("concrete_scene.json", "runtime_scene.json", "status.json", "template.json"):
        (sample_dir / name).write_text("{}", encoding="utf-8")

    sample = load_gt_sample(sample_dir)
    assert sample.fps == 24.0
    assert (sample.width, sample.height, sample.num_frames) == (12, 8, 2)
    assert sample.metadata["source_metadata_format"] == "blender_fluid_passes"
    assert sample.metadata["mask_layout"] == "single_binary"
    assert sample.objects == [{
        "obj_id": 1,
        "name": "liquid",
        "segmentation_id": 1,
        "source_type": "fluid",
    }]

    masks = load_gt_masks(sample, obj_id=1)
    assert len(masks) == 2
    assert masks[0].sum() == 16
    assert masks[1].sum() == 16
    assert masks[0][2, 3]
    assert masks[1][2, 4]


def test_canonical_metadata_still_precedes_renderer_manifest(tmp_path):
    (tmp_path / "render_assets").mkdir()
    (tmp_path / "render_assets" / "blender_manifest.json").write_text("{}")
    canonical = tmp_path / "metadata.json"
    canonical.write_text("{}")
    assert _metadata_path(tmp_path) == canonical
