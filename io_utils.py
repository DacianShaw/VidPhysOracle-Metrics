import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import cv2
import numpy as np


@dataclass
class VideoFrames:
    frame_paths: List[Path]
    fps: float
    width: int
    height: int
    frame_count: int


@dataclass
class GTSample:
    sample_dir: Path
    metadata: Dict[str, Any]
    fps: float
    width: int
    height: int
    num_frames: int
    objects: List[Dict[str, Any]]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_batch_output_dirs(
    manifest: Any,
    output_dir: Path,
    *,
    reserved_names: Iterable[str] = (),
) -> List[tuple[str, Path]]:
    """Validate batch manifest names and ensure non-overlapping destinations under output_dir."""
    if not isinstance(manifest, list):
        raise ValueError("Manifest must be a JSON list")
    root = Path(output_dir).expanduser().resolve()
    reserved_paths = {
        (root / str(res)).resolve(): str(res)
        for res in reserved_names
    }
    resolved: List[tuple[str, Path]] = []
    seen_dirs: Dict[Path, str] = {}
    for idx, item in enumerate(manifest):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {idx} must be a JSON object")
        if "name" in item:
            if item["name"] is None or isinstance(item["name"], (bool, dict, list)):
                raise ValueError(f"Manifest entry {idx} has an invalid sample name: {item['name']!r}")
            name = str(item["name"]).strip()
        else:
            name = f"sample_{idx:04d}"
        if not name:
            raise ValueError(f"Manifest entry {idx} has an empty sample name")
        if Path(name).is_absolute():
            raise ValueError(f"Manifest sample name {name!r} must be a relative path")
        dest = (root / name).resolve()
        if dest == root or not dest.is_relative_to(root):
            raise ValueError(
                f"Manifest sample name {name!r} resolves outside output_dir {root}"
            )
        for reserved_dest, reserved_name in reserved_paths.items():
            if (
                dest == reserved_dest
                or dest.is_relative_to(reserved_dest)
                or reserved_dest.is_relative_to(dest)
            ):
                raise ValueError(
                    f"Manifest sample name {name!r} conflicts with batch output "
                    f"{reserved_name!r} under output_dir {root}"
                )
        for prev_dest, prev_name in seen_dirs.items():
            if dest == prev_dest or dest.is_relative_to(prev_dest) or prev_dest.is_relative_to(dest):
                raise ValueError(
                    f"Manifest sample name {name!r} overlaps with {prev_name!r} "
                    f"under output_dir {root}"
                )
        seen_dirs[dest] = name
        resolved.append((name, dest))
    return resolved


def _declared_object_name(obj: Dict[str, Any]) -> str:
    raw = obj.get("name")
    if raw is None:
        return ""
    return str(raw).strip()


def match_annotated_prediction_objects(
    gt_objects: List[Dict[str, Any]],
    pred_objects: List[Dict[str, Any]],
) -> Dict[int, int]:
    """Match GT objects to annotated prediction-sample objects by unique name or ID."""
    gt_ids = [object_id(obj) for obj in gt_objects]
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError(f"GT metadata contains duplicate object IDs: {gt_ids}")
    pred_ids = [object_id(obj) for obj in pred_objects]
    if len(set(pred_ids)) != len(pred_ids):
        raise ValueError(f"Prediction metadata contains duplicate object IDs: {pred_ids}")

    gt_name_counts: Dict[str, int] = {}
    for obj in gt_objects:
        name = _declared_object_name(obj)
        if name:
            gt_name_counts[name] = gt_name_counts.get(name, 0) + 1

    pred_ids_by_name: Dict[str, List[int]] = {}
    for obj in pred_objects:
        name = _declared_object_name(obj)
        if name:
            pred_ids_by_name.setdefault(name, []).append(object_id(obj))

    pred_id_set = set(pred_ids)
    matched_pred_ids = set()
    mapping: Dict[int, int] = {}
    for obj in gt_objects:
        gt_id = object_id(obj)
        raw_name = _declared_object_name(obj)
        display_name = raw_name or f"obj_{gt_id:04d}"
        if raw_name and raw_name in pred_ids_by_name:
            if gt_name_counts[raw_name] > 1:
                raise ValueError(
                    f"GT metadata contains duplicate object name {raw_name!r}, "
                    "making --pred_sample_dir matching ambiguous"
                )
            if len(pred_ids_by_name[raw_name]) > 1:
                raise ValueError(
                    f"Prediction metadata contains duplicate object name {raw_name!r}, "
                    "making --pred_sample_dir matching ambiguous"
                )
            pred_obj_id = pred_ids_by_name[raw_name][0]
        elif gt_id in pred_id_set:
            pred_obj_id = gt_id
        else:
            raise ValueError(
                f"Prediction sample has no object matching GT object "
                f"{display_name!r} (obj_id={gt_id})"
            )
        if pred_obj_id in matched_pred_ids:
            raise ValueError(
                f"Prediction object {pred_obj_id} matched more than one GT object"
            )
        matched_pred_ids.add(pred_obj_id)
        mapping[gt_id] = pred_obj_id
    return mapping


def file_sha256(path: Path) -> str:
    """Hash a file incrementally, including large video and checkpoint inputs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_id(obj: Dict[str, Any]) -> int:
    """Resolve the canonical ID or the supported legacy ``id`` alias."""
    if "obj_id" in obj:
        return int(obj["obj_id"])
    if "id" in obj:
        return int(obj["id"])
    raise ValueError(f"Object entry is missing obj_id/id: {obj}")


def require_complete_mask_sequence(
    mask_root: Path, obj_ids: List[int], frame_count: int,
) -> None:
    """Require explicit PNGs for every object/frame, including empty masks."""
    missing = []
    for obj_id in obj_ids:
        obj_dir = object_mask_dir(mask_root, obj_id)
        for frame_idx in range(frame_count):
            path = obj_dir / frame_name(frame_idx)
            if not path.is_file():
                missing.append(path)
    if missing:
        preview = ", ".join(str(path) for path in missing[:3])
        suffix = " ..." if len(missing) > 3 else ""
        raise FileNotFoundError(
            "Generated masks must contain one PNG for every object/frame; "
            f"missing {len(missing)} file(s): {preview}{suffix}"
        )


def frame_name(frame_idx: int, suffix: str = ".png") -> str:
    return f"{frame_idx:06d}{suffix}"


def frame_index(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"Frame file name does not end with an integer index: {path}")
    return int(match.group(1))


def sorted_frame_paths(frame_dir: Path) -> List[Path]:
    paths = [
        p for p in frame_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    paths.sort(key=frame_index)
    return paths


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def json_finite_or_none(value: Any) -> Any:
    """Convert NumPy scalars and non-finite floats to strict JSON values."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite_or_none(item) for item in value]
    return value


def save_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            json_finite_or_none(data),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sorted_files_with_suffixes(frame_dir: Path, suffixes: set) -> List[Path]:
    if not frame_dir.exists():
        return []
    paths = [p for p in frame_dir.iterdir() if p.is_file() and p.suffix.lower() in suffixes]
    paths.sort(key=frame_index)
    return paths


def _find_frame_file(frame_dir: Path, frame_idx: int, suffixes: set) -> Path:
    for path in _sorted_files_with_suffixes(frame_dir, suffixes):
        if frame_index(path) == frame_idx:
            return path
    suffix_list = ", ".join(sorted(suffixes))
    raise FileNotFoundError(f"Missing frame {frame_idx:06d} in {frame_dir} with suffixes: {suffix_list}")


def _metadata_path(sample_dir: Path) -> Path:
    canonical = sample_dir / "metadata.json"
    if canonical.exists():
        return canonical

    # Renderer exports also contain scene templates and status JSON files.
    # Their explicit manifest takes precedence over those unrelated JSONs.
    renderer_manifest = sample_dir / "render_assets" / "blender_manifest.json"
    if renderer_manifest.exists():
        return renderer_manifest

    json_paths = sorted(sample_dir.glob("*.json"))
    if len(json_paths) == 1:
        return json_paths[0]
    if not json_paths:
        raise FileNotFoundError(f"Missing metadata.json or sample JSON in: {sample_dir}")
    raise ValueError(f"Multiple JSON files found in {sample_dir}; expected metadata.json or exactly one sample JSON.")


def _count_rendered_frames(sample_dir: Path, metadata: Dict[str, Any]) -> int:
    # Prefer declared Scene-DSL frame_end so sparse optional passes do not truncate the sequence.
    declared = int(metadata.get("render", {}).get("frame_end", 0))
    if declared > 0:
        return declared

    counts = []
    for dirname, suffixes in [
        ("rgb", {".jpg", ".jpeg", ".png"}),
        ("depth", {".npy", ".tif", ".tiff"}),
        ("segmentation", {".tif", ".tiff", ".png"}),
    ]:
        counts.append(len(_sorted_files_with_suffixes(sample_dir / dirname, suffixes)))
    counts = [count for count in counts if count > 0]
    if counts:
        return min(counts)
    return 0


def _matrix_pose(matrix: List[List[float]]) -> Dict[str, Any]:
    return {
        "R": [list(row[:3]) for row in matrix[:3]],
        "t": [float(matrix[0][3]), float(matrix[1][3]), float(matrix[2][3])],
    }


def _load_scene_dsl_object_poses(sample_dir: Path, obj_id_by_name: Dict[str, int]) -> Dict[str, List[Dict[str, Any]]]:
    frames_dir = sample_dir / "object_global_frames"
    frame_paths = _sorted_files_with_suffixes(frames_dir, {".json"})
    if not frame_paths:
        return {}

    poses = {str(obj_id): [] for obj_id in obj_id_by_name.values()}
    expected_idx = 0
    for path in frame_paths:
        idx = frame_index(path)
        if idx != expected_idx:
            raise ValueError(
                f"Non-contiguous object_global_frames in {frames_dir}: "
                f"expected frame {expected_idx:04d}, found {path.name}"
            )
        expected_idx += 1

        frame_data = load_json(path)
        frame_objects = {
            obj.get("name"): obj
            for obj in frame_data.get("objects", [])
            if obj.get("name") in obj_id_by_name
        }
        missing = sorted(set(obj_id_by_name) - set(frame_objects))
        if missing:
            raise ValueError(f"{path} is missing object_global_frames for: {missing}")

        for name, obj_id in obj_id_by_name.items():
            raw_obj = frame_objects[name]
            if "global_frame" not in raw_obj:
                raise ValueError(f"{path} object {name} is missing global_frame.")
            poses[str(obj_id)].append(_matrix_pose(raw_obj["global_frame"]))

    return poses


def _normalize_scene_dsl_metadata(sample_dir: Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
    render = metadata["render"]
    width, height = [int(v) for v in render["resolution"]]
    camera = metadata["camera"]
    intrinsics_matrix = camera["intrinsics_matrix"]
    extrinsics_matrix = camera["extrinsics_matrix"]

    dynamic_names = {
        body["name"]
        for body in metadata.get("entity", {}).get("bodies", [])
        if "name" in body
    }

    objects = []
    object_initial_poses = {}
    obj_id_by_name = {}
    for raw_obj in metadata.get("objects", []):
        name = raw_obj.get("name")
        seg_id = raw_obj.get("segmentation_id")
        if name not in dynamic_names or seg_id is None:
            continue

        obj_id = len(objects) + 1
        objects.append({
            "obj_id": obj_id,
            "name": name,
            "segmentation_id": int(seg_id),
            "source_type": raw_obj.get("type"),
        })
        obj_id_by_name[name] = obj_id
        if "global_frame" in raw_obj:
            object_initial_poses[str(obj_id)] = _matrix_pose(raw_obj["global_frame"])

    normalized = {
        "fps": float(render["frame_rate"]),
        "width": width,
        "height": height,
        "num_frames": _count_rendered_frames(sample_dir, metadata),
        "objects": objects,
        "camera_intrinsics": {
            "fx": float(intrinsics_matrix[0][0]),
            "fy": float(intrinsics_matrix[1][1]),
            "cx": float(intrinsics_matrix[0][2]),
            "cy": float(intrinsics_matrix[1][2]),
        },
        "camera_extrinsics": _matrix_pose(extrinsics_matrix),
        "mask_layout": "segmentation_id",
        "segmentation_dir": "segmentation",
        "depth_dir": "depth",
        "rgb_dir": "rgb",
        "source_metadata_format": "scene_dsl",
        "source_metadata": metadata,
    }
    if object_initial_poses:
        normalized["object_initial_poses"] = object_initial_poses
    if "object_poses" in metadata:
        normalized["object_poses"] = metadata["object_poses"]
    else:
        object_poses = _load_scene_dsl_object_poses(sample_dir, obj_id_by_name)
        if object_poses:
            normalized["object_poses"] = object_poses
            normalized["object_poses_source"] = "object_global_frames"
    return normalized


def _video_fps(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video to determine frame rate: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Video reports an invalid frame rate: {video_path}")
    return fps


def _normalize_blender_softbody_metadata(
    sample_dir: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize renderer output with ``frames/*`` passes and a soft-mesh manifest."""
    if "resolution" not in metadata or "soft_mesh_label" not in metadata:
        raise ValueError(
            "Blender soft-body manifest requires resolution and soft_mesh_label."
        )

    width, height = [int(value) for value in metadata["resolution"]]
    soft_mesh_label = str(metadata["soft_mesh_label"])
    mask_ids = {
        int(raw_id): str(name)
        for raw_id, name in metadata.get("mask_ids", {}).items()
    }
    segmentation_ids = [
        seg_id for seg_id, name in mask_ids.items() if name == soft_mesh_label
    ]
    if len(segmentation_ids) != 1:
        raise ValueError(
            f"Expected exactly one mask ID for soft mesh {soft_mesh_label!r}; "
            f"found {segmentation_ids}."
        )

    video_path = sample_dir / "render.mp4"
    raw_fps = metadata.get("fps", metadata.get("frame_rate"))
    fps = float(raw_fps) if raw_fps is not None else _video_fps(video_path)
    manifest_frames = metadata.get("frames", [])
    num_frames = len(manifest_frames)
    if num_frames == 0:
        num_frames = len(
            _sorted_files_with_suffixes(sample_dir / "frames" / "mask", {".png"})
        )
    if num_frames == 0:
        raise ValueError(f"No rendered soft-body frames found in: {sample_dir}")

    segmentation_id = segmentation_ids[0]
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "objects": [{
            "obj_id": segmentation_id,
            "name": soft_mesh_label,
            "segmentation_id": segmentation_id,
            "source_type": "soft_mesh",
        }],
        "mask_layout": "segmentation_id",
        "segmentation_dir": "frames/mask",
        "depth_dir": "frames/depth",
        "normal_dir": "frames/normal",
        "rgb_dir": "frames/rgb",
        "render_video": "render.mp4",
        "mesh_dir": "render_assets",
        "mesh_pattern": f"{soft_mesh_label}_{{frame_idx:04d}}.obj",
        "source_metadata_format": "blender_softbody_passes",
        "source_metadata": metadata,
    }


def _normalize_blender_fluid_metadata(
    sample_dir: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize renderer output containing a fluid-particle manifest."""
    fluid = metadata.get("fluid", {})
    if "resolution" not in metadata or "label" not in fluid:
        raise ValueError(
            "Blender fluid manifest requires resolution and fluid.label."
        )

    width, height = [int(value) for value in metadata["resolution"]]
    fluid_label = str(fluid["label"])
    mask_ids = {
        int(raw_id): str(name)
        for raw_id, name in metadata.get("mask_ids", {}).items()
    }
    segmentation_ids = [
        seg_id for seg_id, name in mask_ids.items() if name == fluid_label
    ]
    if len(segmentation_ids) != 1:
        raise ValueError(
            f"Expected exactly one mask ID for fluid {fluid_label!r}; "
            f"found {segmentation_ids}."
        )

    video_path = sample_dir / "render.mp4"
    raw_fps = metadata.get("fps", metadata.get("frame_rate"))
    fps = float(raw_fps) if raw_fps is not None else _video_fps(video_path)
    manifest_frames = metadata.get("frames", [])
    num_frames = len(manifest_frames)
    fluid_mask_dir = sample_dir / "frames" / "fluid_mask"
    fluid_mask_count = len(_sorted_files_with_suffixes(fluid_mask_dir, {".png"}))
    if num_frames == 0:
        num_frames = fluid_mask_count
    if num_frames == 0:
        num_frames = len(
            _sorted_files_with_suffixes(sample_dir / "frames" / "mask", {".png"})
        )
    if num_frames == 0:
        raise ValueError(f"No rendered fluid frames found in: {sample_dir}")
    if fluid_mask_count not in (0, num_frames):
        raise ValueError(
            f"Fluid-mask frame count differs from manifest: "
            f"masks={fluid_mask_count}, manifest={num_frames}"
        )

    segmentation_id = segmentation_ids[0]
    normalized = {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "objects": [{
            "obj_id": segmentation_id,
            "name": fluid_label,
            "segmentation_id": segmentation_id,
            "source_type": "fluid",
        }],
        "mask_layout": "single_binary" if fluid_mask_count else "segmentation_id",
        "fluid_mask_dir": "frames/fluid_mask",
        "segmentation_dir": "frames/mask",
        "depth_dir": "frames/depth",
        "normal_dir": "frames/normal",
        "rgb_dir": "frames/rgb",
        "render_video": "render.mp4",
        "particle_dir": "render_assets",
        "particle_pattern": f"{fluid_label}_{{frame_idx:04d}}.ply",
        "source_metadata_format": "blender_fluid_passes",
        "source_metadata": metadata,
    }
    if metadata.get("annotation_status") is not None:
        normalized["annotation_status"] = metadata["annotation_status"]
    fluid_mask_metadata = fluid_mask_dir / "metadata.json"
    if fluid_mask_metadata.exists():
        normalized["fluid_mask_metadata"] = load_json(fluid_mask_metadata)
    return normalized


def _normalize_blender_rigid_metadata(
    sample_dir: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Read dynamic object labels and image passes from a renderer manifest."""
    width, height = [int(value) for value in metadata["resolution"]]
    frames = metadata.get("frames", [])
    dynamic_names = {
        mesh["label"]
        for frame in frames
        for mesh in frame.get("dynamic_meshes", [])
    }
    mask_ids = {
        int(raw_id): str(name)
        for raw_id, name in metadata.get("mask_ids", {}).items()
    }
    objects = []
    for name in sorted(dynamic_names):
        ids = [seg_id for seg_id, label in mask_ids.items() if label == name]
        if len(ids) != 1 or ids[0] <= 0:
            raise ValueError(f"Expected exactly one positive mask ID for rigid object {name!r}; found {ids}.")
        objects.append({
            "obj_id": ids[0],
            "name": name,
            "segmentation_id": ids[0],
            "source_type": "rigid_body",
        })
    if not frames or not objects:
        raise ValueError(f"No rendered rigid-body frames or dynamic object labels in: {sample_dir}")
    objects.sort(key=lambda obj: obj["obj_id"])
    raw_fps = metadata.get("fps", metadata.get("frame_rate"))
    fps = float(raw_fps) if raw_fps is not None else _video_fps(sample_dir / "render.mp4")
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames": len(frames),
        "objects": objects,
        "mask_layout": "segmentation_id",
        "segmentation_dir": "frames/mask",
        "depth_dir": "frames/depth",
        "normal_dir": "frames/normal",
        "rgb_dir": "frames/rgb",
        "render_video": "render.mp4",
        "source_metadata_format": "blender_rigid_passes",
        "source_metadata": metadata,
    }


def load_gt_sample(sample_dir: Path) -> GTSample:
    sample_dir = sample_dir.expanduser().resolve()
    metadata = load_json(_metadata_path(sample_dir))
    if "render" in metadata and "camera" in metadata and "objects" in metadata:
        metadata = _normalize_scene_dsl_metadata(sample_dir, metadata)
    elif metadata.get("fluid") is not None and "pass_outputs" in metadata:
        metadata = _normalize_blender_fluid_metadata(sample_dir, metadata)
    elif (
        metadata.get("soft_mesh_label") in metadata.get("mask_ids", {}).values()
        and "pass_outputs" in metadata
    ):
        metadata = _normalize_blender_softbody_metadata(sample_dir, metadata)
    elif "pass_outputs" in metadata and "frames" in metadata:
        metadata = _normalize_blender_rigid_metadata(sample_dir, metadata)

    required = ["fps", "width", "height", "num_frames", "objects"]
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"metadata.json missing required keys: {missing}")

    fps = float(metadata["fps"])
    width = int(metadata["width"])
    height = int(metadata["height"])
    num_frames = int(metadata["num_frames"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"GT metadata fps must be finite and positive: {fps!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"GT metadata width/height must be positive: {(width, height)}")
    if num_frames <= 0:
        raise ValueError(f"GT metadata num_frames must be positive: {num_frames}")

    return GTSample(
        sample_dir=sample_dir,
        metadata=metadata,
        fps=fps,
        width=width,
        height=height,
        num_frames=num_frames,
        objects=list(metadata["objects"]),
    )


def extract_video_frames(video_path: Path, output_dir: Path) -> VideoFrames:
    video_path = video_path.expanduser().resolve()
    ensure_dir(output_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_paths: List[Path] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video reports an invalid frame rate ({fps!r}): {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            out_path = output_dir / frame_name(idx)
            if not cv2.imwrite(str(out_path), frame_bgr):
                raise RuntimeError(f"Cannot write extracted frame: {out_path}")
            frame_paths.append(out_path)
            idx += 1
    finally:
        cap.release()
    if not frame_paths:
        raise RuntimeError(f"No frames extracted from video: {video_path}")

    return VideoFrames(
        frame_paths=frame_paths,
        fps=fps,
        width=width,
        height=height,
        frame_count=len(frame_paths),
    )


def read_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, image_rgb: np.ndarray) -> None:
    ensure_dir(path.parent)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image_bgr):
        raise RuntimeError(f"Cannot write RGB image: {path}")


def read_mask(path: Path, shape: Optional[tuple] = None) -> np.ndarray:
    if not path.exists():
        if shape is None:
            raise FileNotFoundError(path)
        return np.zeros(shape, dtype=bool)

    mask = read_image_unchanged(path)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask > 0


def write_mask(path: Path, mask: np.ndarray) -> None:
    ensure_dir(path.parent)
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise RuntimeError(f"Cannot write mask image: {path}")


def object_mask_dir(root: Path, obj_id: int) -> Path:
    return root / f"obj_{int(obj_id):04d}"


def read_image_unchanged(path: Path) -> Optional[np.ndarray]:
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            from PIL import Image
            with Image.open(path) as pil_image:
                return np.array(pil_image)
        except Exception:
            pass

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is not None:
        return image

    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        with Image.open(path) as pil_image:
            return np.array(pil_image)
    except Exception:
        return None


def load_masks(
    mask_root: Path, obj_id: int, num_frames: int, height: int, width: int,
    *, require_complete: bool = False,
) -> List[np.ndarray]:
    if require_complete:
        require_complete_mask_sequence(mask_root, [obj_id], num_frames)
    obj_dir = object_mask_dir(mask_root, obj_id)
    masks = [
        read_mask(obj_dir / frame_name(idx), shape=None if require_complete else (height, width))
        for idx in range(num_frames)
    ]
    if any(mask.shape != (height, width) for mask in masks):
        raise ValueError(f"Mask dimensions in {obj_dir} must be {(height, width)}")
    return masks


def _object_entry(sample: GTSample, obj_id: int) -> Dict[str, Any]:
    for obj in sample.objects:
        if int(obj.get("obj_id", obj.get("id", -1))) == int(obj_id):
            return obj
    raise KeyError(f"Unknown obj_id={obj_id}")


def read_segmentation(path: Path) -> np.ndarray:
    segmentation = read_image_unchanged(path)
    if segmentation is None:
        raise RuntimeError(f"Cannot read segmentation map: {path}")
    if segmentation.ndim == 3:
        segmentation = segmentation[:, :, 0]
    return segmentation


def load_segmentation_masks(sample: GTSample, obj_id: int, num_frames: int) -> List[np.ndarray]:
    obj = _object_entry(sample, obj_id)
    if "segmentation_id" not in obj:
        raise ValueError(f"Object {obj_id} does not define segmentation_id.")

    seg_id = int(obj["segmentation_id"])
    seg_dir = sample.sample_dir / sample.metadata.get("segmentation_dir", "segmentation")
    masks = []
    for idx in range(num_frames):
        path = _find_frame_file(seg_dir, idx, {".tif", ".tiff", ".png"})
        masks.append(read_segmentation(path) == seg_id)
    return masks


def load_single_binary_masks(
    sample: GTSample,
    obj_id: int,
    num_frames: int,
) -> List[np.ndarray]:
    if len(sample.objects) != 1:
        raise ValueError(
            "single_binary mask layout supports exactly its one declared object"
        )
    expected_obj_id = int(
        sample.objects[0].get("obj_id", sample.objects[0].get("id"))
    )
    if int(obj_id) != expected_obj_id:
        raise ValueError(
            "single_binary mask layout supports exactly its one declared object"
        )
    mask_dir = sample.sample_dir / sample.metadata["fluid_mask_dir"]
    masks = []
    for idx in range(num_frames):
        path = _find_frame_file(mask_dir, idx, {".png"})
        masks.append(read_mask(path))
    return masks


def load_gt_masks(
    sample: GTSample, obj_id: int, num_frames: Optional[int] = None,
    *, require_complete: bool = False,
) -> List[np.ndarray]:
    count = sample.num_frames if num_frames is None else num_frames
    if sample.metadata.get("mask_layout") == "segmentation_id":
        masks = load_segmentation_masks(sample, obj_id, count)
    elif sample.metadata.get("mask_layout") == "single_binary":
        masks = load_single_binary_masks(sample, obj_id, count)
    else:
        masks = load_masks(
            sample.sample_dir / "masks", obj_id, count, sample.height, sample.width,
            require_complete=require_complete,
        )
    if any(mask.shape != (sample.height, sample.width) for mask in masks):
        raise ValueError(f"GT mask dimensions must match metadata in {sample.sample_dir}")
    return masks


def read_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)

    depth = read_image_unchanged(path)
    if depth is None:
        raise RuntimeError(f"Cannot read depth map: {path}")
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    return depth.astype(np.float32)


def load_depth_dir(depth_dir: Path, num_frames: int) -> List[np.ndarray]:
    depths = []
    for idx in range(num_frames):
        path = _find_frame_file(depth_dir, idx, {".npy", ".tif", ".tiff"})
        depths.append(read_depth(path))
    return depths


def load_depth_sequence(depth_dir: Path) -> List[np.ndarray]:
    """Load a complete, zero-based, contiguous depth sequence."""
    paths = _sorted_files_with_suffixes(depth_dir, {".npy", ".tif", ".tiff"})
    if not paths:
        raise FileNotFoundError(f"No depth frames found in: {depth_dir}")
    for expected_idx, path in enumerate(paths):
        actual_idx = frame_index(path)
        if actual_idx != expected_idx:
            raise ValueError(
                f"Non-contiguous depth sequence in {depth_dir}: expected frame "
                f"{expected_idx:06d}, found {path.name}"
            )
    return [read_depth(path) for path in paths]


def load_gt_depth(sample: GTSample, num_frames: Optional[int] = None) -> List[np.ndarray]:
    count = sample.num_frames if num_frames is None else num_frames
    return load_depth_dir(sample.sample_dir / sample.metadata.get("depth_dir", "depth"), count)


def load_opacity_sequence(
    sample: GTSample, relative_dir: str, num_frames: Optional[int] = None, *, floor: float,
) -> List[np.ndarray]:
    """Load a renderer-declared continuous opacity pass as float32 fields in [0, 1].

    Values below ``floor`` (the pass's declared truncation floor) become zero.
    A missing frame is an input error; this loader never binarizes the pass.
    """
    if not np.isfinite(floor) or not 0.0 <= floor < 1.0:
        raise ValueError("Opacity floor must be finite and within [0, 1)")
    count = sample.num_frames if num_frames is None else num_frames
    opacity_dir = sample.sample_dir / str(relative_dir)
    fields: List[np.ndarray] = []
    for idx in range(count):
        path = _find_frame_file(opacity_dir, idx, {".png"})
        image = read_image_unchanged(path)
        if image is None:
            raise RuntimeError(f"Cannot read opacity pass: {path}")
        if image.ndim == 3:
            image = image[:, :, 0]
        if image.dtype == np.uint16:
            field = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            field = image.astype(np.float32) / 255.0
        else:
            raise ValueError(f"Opacity pass must be a uint8 or uint16 PNG: {path}")
        if field.shape != (sample.height, sample.width):
            raise ValueError(
                f"Opacity pass {path} has shape {field.shape}, "
                f"expected {(sample.height, sample.width)}"
            )
        field[field < floor] = 0.0
        fields.append(field)
    return fields


def load_gt_opacity(
    sample: GTSample, num_frames: Optional[int] = None, *, floor: float,
) -> List[np.ndarray]:
    """Load the declared ``smoke_opacity_dir`` pass of a GT sample."""
    if "smoke_opacity_dir" not in sample.metadata:
        raise ValueError(f"GT sample declares no smoke_opacity_dir: {sample.sample_dir}")
    return load_opacity_sequence(sample, str(sample.metadata["smoke_opacity_dir"]), num_frames, floor=floor)


def load_gt_occluders(
    sample: GTSample, num_frames: Optional[int] = None, *, threshold: float,
) -> List[np.ndarray]:
    """Union of declared opaque-actor passes above ``threshold``, one bool mask per frame.

    ``smoke_occluder_opacity_dirs`` lists passes of actors that can stand in front of
    the smoke. Pixels they cover are unobservable smoke on both sides. An empty
    declaration yields all-false masks.
    """
    if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("Occluder threshold must lie strictly inside (0, 1)")
    count = sample.num_frames if num_frames is None else num_frames
    occluded = [np.zeros((sample.height, sample.width), dtype=bool) for _ in range(count)]
    for relative_dir in sample.metadata.get("smoke_occluder_opacity_dirs", []):
        for idx, field in enumerate(load_opacity_sequence(sample, str(relative_dir), count, floor=0.0)):
            occluded[idx] |= field > threshold
    return occluded


def load_gt_rgb_paths(sample: GTSample, num_frames: Optional[int] = None) -> List[Path]:
    count = sample.num_frames if num_frames is None else num_frames
    rgb_dir = sample.sample_dir / sample.metadata.get("rgb_dir", "rgb")
    all_paths = sorted_frame_paths(rgb_dir)
    by_index = {frame_index(path): path for path in all_paths}
    paths = []
    for idx in range(count):
        if idx not in by_index:
            raise FileNotFoundError(f"Missing GT RGB frame index {idx:06d} in: {rgb_dir}")
        paths.append(by_index[idx])
    return paths
