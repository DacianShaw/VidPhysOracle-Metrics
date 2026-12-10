import hashlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from io_utils import ensure_dir, read_rgb


DEFAULT_MAX_VALID_DEPTH = 1e6
RIGIDBENCH_MAX_VALID_DEPTH = 100.0
_DEPTH_CACHE_VERSION = 2
_DEPTH_CACHE_METADATA = "cache_metadata.json"


def _valid_depth_mask(
    pred: np.ndarray,
    gt: np.ndarray,
    max_valid_depth: Optional[float],
) -> np.ndarray:
    if pred.shape != gt.shape:
        raise ValueError(f"Depth shapes differ: pred={pred.shape}, gt={gt.shape}")

    valid = (pred > 0) & (gt > 0) & np.isfinite(pred) & np.isfinite(gt)
    if max_valid_depth is not None:
        if max_valid_depth <= 0:
            raise ValueError("max_valid_depth must be positive or None.")
        valid &= gt < max_valid_depth
    return valid


def si_mse(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    max_valid_depth: Optional[float] = DEFAULT_MAX_VALID_DEPTH,
) -> float:
    pred = np.asarray(pred_depth, dtype=np.float64)
    gt = np.asarray(gt_depth, dtype=np.float64)
    valid = _valid_depth_mask(pred, gt, max_valid_depth)
    if not np.any(valid):
        return float("nan")

    delta = np.log(pred[valid]) - np.log(gt[valid])
    return float(np.var(delta))


def affine_align_depth_sequence(
    pred_depths: Sequence[np.ndarray],
    gt_depths: Sequence[np.ndarray],
    max_valid_depth: Optional[float] = RIGIDBENCH_MAX_VALID_DEPTH,
) -> tuple[list[np.ndarray], float, float]:
    """Fit one clip-level affine mapping in disparity space.

    Fits ``gt_disparity = scale * pred_disparity + shift`` over valid clip
    pixels before converting aligned disparity back to depth. Expects positive
    predicted depth maps.
    """
    if len(pred_depths) != len(gt_depths):
        raise ValueError(
            f"Depth sequence lengths differ: pred={len(pred_depths)}, "
            f"gt={len(gt_depths)}"
        )
    pred_disparities = []
    fit_pred = []
    fit_gt = []
    for frame_idx, (pred_depth, gt_depth) in enumerate(
        zip(pred_depths, gt_depths)
    ):
        pred = np.asarray(pred_depth, dtype=np.float64)
        gt = np.asarray(gt_depth, dtype=np.float64)
        if pred.shape != gt.shape:
            raise ValueError(
                f"Depth shapes differ at frame {frame_idx}: "
                f"pred={pred.shape}, gt={gt.shape}"
            )
        pred_disp = np.full(pred.shape, np.nan, dtype=np.float64)
        positive_pred = (pred > 0) & np.isfinite(pred)
        np.divide(1.0, pred, out=pred_disp, where=positive_pred)
        pred_disparities.append(pred_disp)

        valid = positive_pred & (gt > 0) & np.isfinite(gt)
        if max_valid_depth is not None:
            if max_valid_depth <= 0:
                raise ValueError("max_valid_depth must be positive or None.")
            valid &= gt < max_valid_depth
        if np.any(valid):
            fit_pred.append(pred_disp[valid])
            fit_gt.append(1.0 / gt[valid])

    if not fit_pred:
        return (
            [np.full_like(disp, np.nan, dtype=np.float32) for disp in pred_disparities],
            float("nan"),
            float("nan"),
        )

    pred_values = np.concatenate(fit_pred)
    gt_values = np.concatenate(fit_gt)
    design = np.column_stack([pred_values, np.ones(pred_values.size)])
    coefficients, *_ = np.linalg.lstsq(design, gt_values, rcond=None)
    scale, shift = [float(value) for value in coefficients]

    aligned_depths = []
    for pred_disp in pred_disparities:
        aligned_disp = scale * pred_disp + shift
        aligned_depth = np.full(aligned_disp.shape, np.nan, dtype=np.float64)
        positive = (aligned_disp > 0) & np.isfinite(aligned_disp)
        np.divide(1.0, aligned_disp, out=aligned_depth, where=positive)
        aligned_depths.append(aligned_depth.astype(np.float32))
    return aligned_depths, scale, shift


def rigidbench_si_mse_sequence(
    pred_depths: Sequence[np.ndarray],
    gt_depths: Sequence[np.ndarray],
    max_valid_depth: Optional[float] = RIGIDBENCH_MAX_VALID_DEPTH,
) -> tuple[float, list[float], float, float]:
    """Return official-style mean per-frame SI-MSE and alignment metadata."""
    aligned, scale, shift = affine_align_depth_sequence(
        pred_depths,
        gt_depths,
        max_valid_depth=max_valid_depth,
    )
    frame_scores = [
        si_mse(pred, gt, max_valid_depth=max_valid_depth)
        for pred, gt in zip(aligned, gt_depths)
    ]
    finite = np.asarray(frame_scores, dtype=np.float64)
    score = (
        float(np.nanmean(finite))
        if np.any(np.isfinite(finite))
        else float("nan")
    )
    return score, frame_scores, scale, shift


def _depth_path(output_dir: Path, frame_idx: int) -> Path:
    return output_dir / f"{frame_idx:06d}.npy"


def _load_cached_depths(
    output_dir: Path,
    count: int,
    expected_metadata: dict,
) -> Optional[list[np.ndarray]]:
    metadata_path = output_dir / _DEPTH_CACHE_METADATA
    if not metadata_path.exists():
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            cached_metadata = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    if cached_metadata != expected_metadata:
        return None

    paths = [_depth_path(output_dir, idx) for idx in range(count)]
    if not all(path.exists() for path in paths):
        return None
    try:
        return [np.load(path).astype(np.float32) for path in paths]
    except (OSError, ValueError):
        return None


def _hash_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _file_signature(path: Path) -> dict:
    path = path.expanduser().resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _depth_cache_metadata(
    frame_paths: Sequence[Path],
    checkpoint_path: Path,
    video_depth_anything_dir: Optional[Path],
    encoder: str,
    metric: bool,
    input_size: int,
    max_res: int,
    fp32: bool,
    device: str,
) -> dict:
    repo_path = None
    implementation = None
    if video_depth_anything_dir:
        repo = video_depth_anything_dir.expanduser().resolve()
        repo_path = str(repo)
        implementation_path = repo / "video_depth_anything" / "video_depth.py"
        if implementation_path.exists():
            implementation = _file_signature(implementation_path)

    return {
        "version": _DEPTH_CACHE_VERSION,
        "output_semantics": "depth",
        "frame_count": len(frame_paths),
        "frames_sha256": _hash_files(frame_paths),
        "checkpoint": _file_signature(checkpoint_path),
        "video_depth_anything_dir": repo_path,
        "implementation": implementation,
        "encoder": encoder,
        "metric": metric,
        "input_size": input_size,
        "max_res": max_res,
        "fp32": fp32,
        "device": device,
    }


def _save_depth_cache(output_dir: Path, depths: Sequence[np.ndarray], metadata: dict) -> None:
    for idx, depth in enumerate(depths):
        np.save(_depth_path(output_dir, idx), np.asarray(depth, dtype=np.float32))
    with open(output_dir / _DEPTH_CACHE_METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def relative_disparities_to_depths(disparities: Sequence[np.ndarray]) -> list[np.ndarray]:
    depths = []
    for disparity in disparities:
        disparity = np.asarray(disparity, dtype=np.float32)
        valid = (disparity > 0) & np.isfinite(disparity)
        depth = np.zeros_like(disparity, dtype=np.float32)
        np.divide(1.0, disparity, out=depth, where=valid)
        depth[~np.isfinite(depth)] = 0.0
        depths.append(depth)
    return depths


def _resolve_vda_checkpoint(
    video_depth_anything_dir: Optional[Path],
    checkpoint: Optional[Path],
    encoder: str,
    metric: bool,
) -> Path:
    if checkpoint:
        path = checkpoint.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Video-Depth-Anything checkpoint does not exist: {path}")
        return path

    checkpoint_name = "metric_video_depth_anything" if metric else "video_depth_anything"
    if video_depth_anything_dir:
        candidate = video_depth_anything_dir.expanduser().resolve() / "checkpoints" / f"{checkpoint_name}_{encoder}.pth"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Missing Video-Depth-Anything checkpoint. Provide --vda_checkpoint, or set "
        "--video_depth_anything_dir to a checkout containing "
        f"checkpoints/{checkpoint_name}_{encoder}.pth."
    )


def _import_video_depth_anything(video_depth_anything_dir: Optional[Path]):
    if video_depth_anything_dir:
        repo = video_depth_anything_dir.expanduser().resolve()
        if not repo.exists():
            raise FileNotFoundError(f"Video-Depth-Anything repo does not exist: {repo}")
        sys.path.insert(0, str(repo))

    try:
        from video_depth_anything.video_depth import VideoDepthAnything
    except ImportError as exc:
        raise RuntimeError(
            "Video-Depth-Anything is not importable. Install it, or pass "
            "--video_depth_anything_dir /path/to/Video-Depth-Anything."
        ) from exc

    return VideoDepthAnything


def _resize_frames_to_max_res(frames: Sequence[np.ndarray], max_res: int) -> tuple[list[np.ndarray], tuple[int, int]]:
    if not frames:
        return [], (0, 0)

    height, width = frames[0].shape[:2]
    if max_res <= 0 or max(height, width) <= max_res:
        return list(frames), (height, width)

    scale = max_res / float(max(height, width))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = [cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA) for frame in frames]
    return resized, (height, width)


def _resize_depths_to_shape(depths: Sequence[np.ndarray], shape: tuple[int, int]) -> list[np.ndarray]:
    height, width = shape
    resized = []
    for depth in depths:
        arr = np.asarray(depth, dtype=np.float32)
        if arr.shape[:2] != (height, width):
            arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR)
        resized.append(arr.astype(np.float32))
    return resized


def estimate_depth_for_frames(
    frame_paths,
    output_dir,
    video_depth_anything_dir: Optional[Path] = None,
    checkpoint: Optional[Path] = None,
    encoder: str = "vitl",
    metric: bool = False,
    input_size: int = 518,
    max_res: int = 1280,
    fp32: bool = False,
):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    frame_paths = [Path(path) for path in frame_paths]
    if encoder not in {"vits", "vitb", "vitl"}:
        raise ValueError(f"Unsupported Video-Depth-Anything encoder: {encoder}")

    checkpoint_path = _resolve_vda_checkpoint(video_depth_anything_dir, checkpoint, encoder, metric)

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Video-Depth-Anything requires torch.") from exc

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    effective_fp32 = fp32 or device == "cpu"
    cache_metadata = _depth_cache_metadata(
        frame_paths,
        checkpoint_path,
        video_depth_anything_dir,
        encoder,
        metric,
        input_size,
        max_res,
        effective_fp32,
        device,
    )
    cached = _load_cached_depths(output_dir, len(frame_paths), cache_metadata)
    if cached is not None:
        return cached

    VideoDepthAnything = _import_video_depth_anything(video_depth_anything_dir)

    model = VideoDepthAnything(**model_configs[encoder], metric=metric)
    state = torch.load(str(checkpoint_path), map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    frames = [read_rgb(path) for path in frame_paths]
    frames_for_model, original_shape = _resize_frames_to_max_res(frames, max_res=max_res)

    frames_for_model = np.stack(frames_for_model)

    with torch.no_grad():
        depths, _ = model.infer_video_depth(
            frames_for_model,
            target_fps=-1,
            input_size=input_size,
            device=device,
            fp32=effective_fp32,
        )

    depths = _resize_depths_to_shape(depths, original_shape)
    if len(depths) != len(frame_paths):
        raise RuntimeError(
            f"Video-Depth-Anything returned {len(depths)} depth maps for {len(frame_paths)} frames."
        )

    if not metric:
        depths = relative_disparities_to_depths(depths)

    _save_depth_cache(output_dir, depths, cache_metadata)
    return depths
