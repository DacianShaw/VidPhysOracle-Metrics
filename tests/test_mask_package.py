import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import frame_name, object_mask_dir, write_mask
from io_utils import file_sha256
from mask_package import MASK_PACKAGE_FORMAT, resolve_mask_package


def _write_package(root: Path, video: Path, frame_count: int = 3) -> Path:
    mask_root = root / "masks"
    obj_dir = object_mask_dir(mask_root, 1)
    for frame_idx in range(frame_count):
        mask = np.zeros((8, 12), dtype=bool)
        mask[2:6, 3:7] = True
        write_mask(obj_dir / frame_name(frame_idx), mask)
    manifest = {
        "format": MASK_PACKAGE_FORMAT,
        "source_video": {
            "path": str(video),
            "sha256": file_sha256(video),
            "frame_count": frame_count,
            "fps": 24.0,
            "width": 12,
            "height": 8,
        },
        "mask_sequence": {
            "root": "masks",
            "frame_count": frame_count,
            "fps": 24.0,
            "width": 12,
            "height": 8,
        },
        "objects": [{"obj_id": 1, "name": "liquid"}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return mask_root


def test_resolve_versioned_mask_package_validates_provenance(tmp_path):
    video = tmp_path / "prediction.mp4"
    video.write_bytes(b"stable fake video content")
    package = tmp_path / "package"
    package.mkdir()
    expected_mask_root = _write_package(package, video)

    mask_root, metadata = resolve_mask_package(
        package,
        source_video=video,
        frame_count=3,
        fps=24.0,
        width=12,
        height=8,
        object_ids=[1],
    )

    assert mask_root == expected_mask_root.resolve()
    assert metadata["format"] == MASK_PACKAGE_FORMAT


def test_mask_package_rejects_different_video_content(tmp_path):
    video = tmp_path / "prediction.mp4"
    video.write_bytes(b"original")
    package = tmp_path / "package"
    package.mkdir()
    _write_package(package, video)
    video.write_bytes(b"changed")

    with pytest.raises(ValueError, match="different video content"):
        resolve_mask_package(
            package,
            source_video=video,
            frame_count=3,
            fps=24.0,
            width=12,
            height=8,
            object_ids=[1],
        )


def test_legacy_mask_directory_remains_supported(tmp_path):
    video = tmp_path / "prediction.mp4"
    video.write_bytes(b"video")
    mask_root = tmp_path / "legacy_masks"
    mask_root.mkdir()

    resolved, metadata = resolve_mask_package(
        mask_root,
        source_video=video,
        frame_count=3,
        fps=24.0,
        width=12,
        height=8,
        object_ids=[1],
    )

    assert resolved == mask_root.resolve()
    assert metadata is None
