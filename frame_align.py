from pathlib import Path
from typing import Iterator, List, Sequence

import numpy as np


def evaluated_frame_count(gt_count: int, gt_fps: float, src_count: int, src_fps: float) -> int:
    if gt_count <= 0 or src_count <= 0:
        return 0
    src_last_time = (src_count - 1) / src_fps
    count = 0
    for idx in range(gt_count):
        if idx / gt_fps <= src_last_time + 1e-9:
            count += 1
    return count


def nearest_source_indices(dst_count: int, dst_fps: float, src_count: int, src_fps: float) -> List[int]:
    indices = []
    for idx in range(dst_count):
        t = idx / dst_fps
        src_idx = int(round(t * src_fps))
        indices.append(max(0, min(src_count - 1, src_idx)))
    return indices


def align_sequence_nearest(
    source: Sequence,
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> List:
    indices = nearest_source_indices(dst_count, dst_fps, len(source), src_fps)
    return [source[idx] for idx in indices]


def align_rgb_frames_nearest(
    src_paths: Sequence[Path],
    src_fps: float,
    dst_fps: float,
    dst_count: int,
    output_dir: Path,
) -> List[Path]:
    from io_utils import ensure_dir, frame_name, read_rgb, write_rgb

    ensure_dir(output_dir)
    indices = nearest_source_indices(dst_count, dst_fps, len(src_paths), src_fps)
    aligned_paths = []
    for dst_idx, src_idx in enumerate(indices):
        image_rgb = read_rgb(src_paths[src_idx])
        out_path = output_dir / frame_name(dst_idx)
        write_rgb(out_path, image_rgb)
        aligned_paths.append(out_path)
    return aligned_paths


def iter_interpolated_rgb_frames_linear(
    src_paths: Sequence[Path],
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> Iterator[np.ndarray]:
    """Stream linearly interpolated RGB frames at destination timestamps in float64 [0, 1]."""
    from io_utils import read_rgb

    if not src_paths:
        raise ValueError("Cannot align an empty RGB sequence")
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Frame rates must be positive")
    source_count = len(src_paths)
    cached_idx = -1
    cached_rgb = None

    def load_frame(idx: int) -> np.ndarray:
        nonlocal cached_idx, cached_rgb
        if idx == cached_idx and cached_rgb is not None:
            return cached_rgb
        arr = read_rgb(src_paths[idx]).astype(np.float64) / 255.0
        cached_idx = idx
        cached_rgb = arr
        return arr

    for dst_idx in range(dst_count):
        position = min(dst_idx / dst_fps * src_fps, source_count - 1)
        left = int(np.floor(position))
        right = min(left + 1, source_count - 1)
        weight = float(position - left)
        left_rgb = load_frame(left)
        if right == left or weight == 0.0:
            yield left_rgb
        else:
            right_rgb = load_frame(right)
            yield (1.0 - weight) * left_rgb + weight * right_rgb


def interpolate_rgb_frames_linear(
    src_paths: Sequence[Path],
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> List[np.ndarray]:
    """Linearly interpolate RGB frames at destination timestamps in float64 [0, 1]."""
    return list(iter_interpolated_rgb_frames_linear(src_paths, src_fps, dst_fps, dst_count))


def align_rgb_frames_linear(
    src_paths: Sequence[Path],
    src_fps: float,
    dst_fps: float,
    dst_count: int,
    output_dir: Path,
) -> List[Path]:
    """Linearly interpolate RGB frames at destination timestamps and write PNGs."""
    from io_utils import ensure_dir, frame_name, read_rgb, write_rgb

    if not src_paths:
        raise ValueError("Cannot align an empty RGB sequence")
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Frame rates must be positive")
    ensure_dir(output_dir)
    source_count = len(src_paths)
    aligned_paths = []
    for dst_idx in range(dst_count):
        position = min(dst_idx / dst_fps * src_fps, source_count - 1)
        left = int(np.floor(position))
        right = min(left + 1, source_count - 1)
        weight = float(position - left)
        left_rgb = read_rgb(src_paths[left]).astype(np.float32)
        if right == left or weight == 0.0:
            aligned = left_rgb
        else:
            right_rgb = read_rgb(src_paths[right]).astype(np.float32)
            aligned = (1.0 - weight) * left_rgb + weight * right_rgb
        out_path = output_dir / frame_name(dst_idx)
        write_rgb(out_path, np.clip(np.rint(aligned), 0, 255).astype(np.uint8))
        aligned_paths.append(out_path)
    return aligned_paths


def align_tracks_linear(
    tracks: np.ndarray,
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> np.ndarray:
    """Linearly interpolate a ``K x T x 2`` point-track array."""
    array = np.asarray(tracks)
    if array.ndim != 3 or array.shape[2] != 2:
        raise ValueError(f"Tracks must have shape KxTx2, got {array.shape}")
    if array.shape[1] == 0:
        raise ValueError("Cannot align tracks with no frames")
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Frame rates must be positive")

    src_times = np.arange(array.shape[1], dtype=np.float64) / src_fps
    dst_times = np.arange(dst_count, dtype=np.float64) / dst_fps
    dst_times = np.clip(dst_times, 0.0, src_times[-1])
    output = np.empty((array.shape[0], dst_count, 2), dtype=np.float64)
    for point_idx in range(array.shape[0]):
        for coordinate in range(2):
            output[point_idx, :, coordinate] = np.interp(
                dst_times,
                src_times,
                array[point_idx, :, coordinate],
            )
    output_dtype = array.dtype if np.issubdtype(array.dtype, np.floating) else np.float32
    return output.astype(output_dtype)


def align_numeric_sequence_linear(
    source: Sequence[np.ndarray],
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> List[np.ndarray]:
    """Linearly interpolate equally shaped numeric arrays in physical time."""
    if not source:
        raise ValueError("Cannot align an empty numeric sequence")
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Frame rates must be positive")
    first = np.asarray(source[0])
    if any(np.asarray(value).shape != first.shape for value in source):
        raise ValueError("Numeric sequence arrays must all have the same shape")

    result = []
    for dst_idx in range(dst_count):
        position = min(dst_idx / dst_fps * src_fps, len(source) - 1)
        left = int(np.floor(position))
        right = min(left + 1, len(source) - 1)
        weight = float(position - left)
        left_value = np.asarray(source[left], dtype=np.float64)
        if right == left or weight == 0.0:
            aligned = left_value
        else:
            right_value = np.asarray(source[right], dtype=np.float64)
            aligned = (1.0 - weight) * left_value + weight * right_value
        result.append(aligned.astype(np.float32))
    return result


def align_visibility_nearest(
    visibility: np.ndarray,
    src_fps: float,
    dst_fps: float,
    dst_count: int,
) -> np.ndarray:
    """Nearest-neighbor temporal alignment for a ``K x T`` visibility array."""
    array = np.asarray(visibility, dtype=bool)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"Visibility must have shape KxT with T>0, got {array.shape}")
    indices = nearest_source_indices(dst_count, dst_fps, array.shape[1], src_fps)
    return array[:, indices]
