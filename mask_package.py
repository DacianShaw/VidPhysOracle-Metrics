"""Versioned, reviewable mask packages shared by physics evaluators."""

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from io_utils import file_sha256, frame_index, load_json, object_mask_dir, sorted_frame_paths


MASK_PACKAGE_FORMAT = "world_model_mask_package_v1"
MASK_PACKAGE_MANIFEST = "manifest.json"


def _require_strict_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Mask package {label} must be an integer, got {value!r}")
    return int(value)


def _require_positive_finite_float(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Mask package {label} must be a finite positive number, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mask package {label} must be a finite positive number, got {value!r}") from exc
    if not np.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"Mask package {label} must be a finite positive number, got {value!r}")
    return numeric


def resolve_mask_package(
    input_path: Path,
    *,
    source_video: Path,
    frame_count: int,
    fps: float,
    width: int,
    height: int,
    object_ids: Iterable[int],
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Resolve either a v1 package root or a legacy canonical mask directory."""
    input_path = input_path.expanduser().resolve()
    manifest_path = input_path / MASK_PACKAGE_MANIFEST
    if not manifest_path.exists():
        return input_path, None

    metadata = load_json(manifest_path)
    if metadata.get("format") != MASK_PACKAGE_FORMAT:
        raise ValueError(
            f"Unsupported mask package format in {manifest_path}: "
            f"{metadata.get('format')!r}"
        )
    mask_sequence = metadata.get("mask_sequence", {})
    relative_root = str(mask_sequence.get("root", "masks"))
    mask_root = (input_path / relative_root).resolve()
    if not mask_root.is_dir():
        raise ValueError(f"Mask package directory is missing: {mask_root}")

    for key, actual in {
        "frame_count": int(frame_count),
        "width": int(width),
        "height": int(height),
    }.items():
        if _require_strict_int(mask_sequence.get(key), f"mask_sequence.{key}") != actual:
            raise ValueError(
                f"Mask package mask_sequence.{key}={mask_sequence.get(key)!r} "
                f"does not match prediction video {key}={actual}"
            )
    fps = _require_positive_finite_float(fps, "prediction video fps")
    mask_fps = _require_positive_finite_float(mask_sequence.get("fps"), "mask_sequence.fps")
    fps_tolerance = max(1e-3, abs(fps) * 1e-4)
    if abs(mask_fps - fps) > fps_tolerance:
        raise ValueError(
            f"Mask package mask_sequence.fps={mask_fps} does not match "
            f"prediction video fps={fps}"
        )

    source = metadata.get("source_video", {})
    expected = {
        "frame_count": int(frame_count),
        "width": int(width),
        "height": int(height),
    }
    for key, actual in expected.items():
        if _require_strict_int(source.get(key), f"source_video.{key}") != actual:
            raise ValueError(
                f"Mask package source_video.{key}={source.get(key)!r} "
                f"does not match prediction video {key}={actual}"
            )
    package_fps = _require_positive_finite_float(source.get("fps"), "source_video.fps")
    if abs(package_fps - fps) > fps_tolerance:
        raise ValueError(
            f"Mask package source_video.fps={package_fps} does not match "
            f"prediction video fps={fps}"
        )

    source_video = source_video.expanduser().resolve()
    expected_hash = source.get("sha256")
    if not expected_hash:
        raise ValueError(f"Mask package has no source_video.sha256: {manifest_path}")
    actual_hash = file_sha256(source_video)
    if actual_hash != expected_hash:
        raise ValueError(
            "Mask package was prepared from different video content: "
            f"expected sha256={expected_hash}, actual sha256={actual_hash}"
        )

    raw_objects = metadata.get("objects", [])
    if not isinstance(raw_objects, list):
        raise ValueError("Mask package metadata.objects must be a list")
    package_id_list = []
    for idx, obj in enumerate(raw_objects):
        if not isinstance(obj, dict) or "obj_id" not in obj:
            raise ValueError(f"Mask package objects[{idx}] is missing obj_id: {obj!r}")
        package_id_list.append(_require_strict_int(obj["obj_id"], f"objects[{idx}].obj_id"))
    if len(set(package_id_list)) != len(package_id_list):
        raise ValueError(f"Mask package metadata contains duplicate object IDs: {package_id_list}")
    package_ids = set(package_id_list)
    required_ids = {int(obj_id) for obj_id in object_ids}
    missing_ids = sorted(required_ids - package_ids)
    if missing_ids:
        raise ValueError(f"Mask package is missing object IDs: {missing_ids}")

    for obj_id in sorted(required_ids):
        obj_dir = object_mask_dir(mask_root, obj_id)
        if not obj_dir.is_dir():
            raise ValueError(f"Mask package is missing object directory: {obj_dir}")
        paths = sorted_frame_paths(obj_dir)
        indices = [frame_index(path) for path in paths]
        if indices != list(range(frame_count)):
            raise ValueError(
                f"Mask package object {obj_id} must contain contiguous frames "
                f"0..{frame_count - 1}; found {indices[:3]}...{indices[-3:] if indices else []}"
            )
        for path in paths:
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise ValueError(f"Cannot read prepared mask: {path}")
            if mask.ndim != 2:
                raise ValueError(f"Prepared mask must be single-channel: {path}")
            if mask.shape[:2] != (height, width):
                raise ValueError(
                    f"Prepared mask {path} has shape {mask.shape[:2]}, "
                    f"expected {(height, width)}"
                )
            values = set(int(value) for value in np.unique(mask))
            if not values.issubset({0, 1, 255}):
                raise ValueError(
                    f"Prepared mask must be binary (0/1/255): {path}; "
                    f"found values {sorted(values)[:10]}"
                )
    return mask_root, metadata
