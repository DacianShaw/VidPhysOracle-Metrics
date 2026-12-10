from functools import lru_cache
import hashlib
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from io_utils import read_rgb


def _to_float_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty HxWx3 RGB image")
    arr = image.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("RGB image contains non-finite values")
    # uint8 values 0 and 1 are dark pixels, not normalized black and white.
    if image.dtype == np.uint8:
        arr = arr / 255.0
    elif not np.issubdtype(image.dtype, np.floating):
        raise ValueError("RGB image must be uint8 [0,255] or float [0,1]")
    if np.any(arr < 0) or np.any(arr > 1):
        raise ValueError("Floating-point RGB image must be in [0,1]")
    return arr


def ssim_rgb(pred_rgb: np.ndarray, gt_rgb: np.ndarray, device: str = "cpu") -> float:
    try:
        import torch
        from pytorch_msssim import ssim as torch_ssim
    except ImportError as exc:
        raise RuntimeError(
            "SSIM requested but pytorch-msssim is not installed."
        ) from exc

    if pred_rgb.shape != gt_rgb.shape:
        raise ValueError("Perceptual RGB shapes differ")
    if min(pred_rgb.shape[:2]) < 11:
        raise ValueError("SSIM requires an image at least 11x11; no implicit resizing")
    pred = torch.from_numpy(_to_float_rgb(pred_rgb)).permute(2, 0, 1).unsqueeze(0).to(device)
    gt = torch.from_numpy(_to_float_rgb(gt_rgb)).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        return float(
            torch_ssim(gt, pred, data_range=1.0, size_average=True,
                       win_size=11, win_sigma=1.5, nonnegative_ssim=False).item()
        )


def lpips_backbone_path() -> Path:
    import torch
    from torchvision.models import AlexNet_Weights

    return Path(torch.hub.get_dir()) / "checkpoints" / Path(AlexNet_Weights.IMAGENET1K_V1.url).name


@lru_cache(maxsize=2)
def _lpips_model(device: str = "cpu"):
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("LPIPS requested but the lpips package is not installed.") from exc
    if not lpips_backbone_path().is_file():
        raise FileNotFoundError(
            f"LPIPS requires cached pretrained AlexNet weights at {lpips_backbone_path()}. "
            "Populate the PyTorch cache first (or set TORCH_HOME); evaluation never downloads weights."
        )
    model = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device)
    model.eval().requires_grad_(False)
    return model


def lpips_rgb(pred_rgb: np.ndarray, gt_rgb: np.ndarray, device: str = "cpu") -> float:
    import torch

    if pred_rgb.shape != gt_rgb.shape:
        raise ValueError("Perceptual RGB shapes differ")
    if min(pred_rgb.shape[:2]) < 32:
        raise ValueError("LPIPS requires an image at least 32x32; no implicit resizing")
    pred = torch.from_numpy(_to_float_rgb(pred_rgb)).permute(2, 0, 1).unsqueeze(0).to(device)
    gt = torch.from_numpy(_to_float_rgb(gt_rgb)).permute(2, 0, 1).unsqueeze(0).to(device)
    model = _lpips_model(device)
    pred = pred * 2.0 - 1.0
    gt = gt * 2.0 - 1.0
    with torch.no_grad():
        return float(model(pred, gt).item())


def _to_float64_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty HxWx3 RGB image")
    arr = image.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("RGB image contains non-finite values")
    if image.dtype == np.uint8:
        arr = arr / 255.0
    elif not np.issubdtype(image.dtype, np.floating):
        raise ValueError("RGB image must be uint8 [0,255] or float [0,1]")
    if np.any(arr < 0) or np.any(arr > 1):
        raise ValueError("Floating-point RGB image must be in [0,1]")
    return arr


def rgb_increment_neg_mse(
    pred_curr: np.ndarray,
    pred_prev: np.ndarray,
    gt_curr: np.ndarray,
    gt_prev: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Negative MSE between consecutive signed RGB increments in [0, 1].

    Higher is better (0.0 for identical increments). Pixels excluded by
    ``valid_mask`` are omitted from both numerator and denominator.
    """
    if not (pred_curr.shape == pred_prev.shape == gt_curr.shape == gt_prev.shape):
        raise ValueError("RGB temporal baseline frame shapes differ")
    p_curr = _to_float64_rgb(pred_curr)
    p_prev = _to_float64_rgb(pred_prev)
    g_curr = _to_float64_rgb(gt_curr)
    g_prev = _to_float64_rgb(gt_prev)
    diff = (p_curr - p_prev) - (g_curr - g_prev)
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != pred_curr.shape[:2]:
            raise ValueError(
                f"RGB temporal baseline valid-mask shape {valid.shape} does not match "
                f"RGB shape {pred_curr.shape[:2]}"
            )
        if not np.any(valid):
            return float("nan")
        diff = diff[valid]
    mse = float(np.mean(diff * diff))
    return 0.0 if mse == 0.0 else -mse


def rgb_temporal_baseline_stream(
    pred_rgbs: Iterable[np.ndarray],
    gt_rgbs: Iterable[np.ndarray],
    valid_mask: Optional[np.ndarray] = None,
    start_frame: int = 1,
) -> Tuple[List[float], float, int]:
    """Paper §4.4 RGB temporal baseline streamed over adjacent aligned RGB pairs.

    Accepts uint8 [0, 255] or float [0, 1] HxWx3 arrays without buffering the
    entire clip in memory. Returns ``(per_frame_scores, mean_score, transition_count)``
    where index 0 is NaN and target transitions cover ``range(max(1, start_frame), N)``.
    A one-frame sequence returns ``([nan], nan, 0)``.
    """
    if isinstance(start_frame, (bool, np.bool_)) or not isinstance(start_frame, (int, np.integer)) or int(start_frame) < 0:
        raise ValueError("start_frame must be a non-negative integer")
    sentinel = object()
    pairs = zip_longest(pred_rgbs, gt_rgbs, fillvalue=sentinel)
    first_pair = next(pairs, None)
    if first_pair is None or first_pair[0] is sentinel or first_pair[1] is sentinel:
        raise ValueError("RGB temporal baseline sequences must be nonempty and have equal lengths")
    first_pred = np.asarray(first_pair[0])
    first_gt = np.asarray(first_pair[1])
    if first_pred.shape != first_gt.shape:
        raise ValueError(
            f"Perceptual RGB shapes differ: pred={first_pred.shape}, gt={first_gt.shape}"
        )
    valid = None
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != first_gt.shape[:2]:
            raise ValueError(
                f"RGB temporal baseline valid-mask shape {valid.shape} does not match "
                f"RGB shape {first_gt.shape[:2]}"
            )
    frame_scores: List[float] = [float("nan")]
    prev_pred, prev_gt = first_pred, first_gt
    for idx, (raw_pred, raw_gt) in enumerate(pairs, start=1):
        if raw_pred is sentinel or raw_gt is sentinel:
            raise ValueError("RGB temporal baseline sequences must be nonempty and have equal lengths")
        curr_pred = np.asarray(raw_pred)
        curr_gt = np.asarray(raw_gt)
        if curr_pred.shape != first_gt.shape or curr_gt.shape != first_gt.shape:
            raise ValueError(f"RGB temporal baseline frame {idx} does not match the GT canvas")
        frame_scores.append(
            rgb_increment_neg_mse(curr_pred, prev_pred, curr_gt, prev_gt, valid_mask=valid)
        )
        prev_pred, prev_gt = curr_pred, curr_gt
    transition_start = max(1, int(start_frame))
    target_scores = [score for score in frame_scores[transition_start:] if np.isfinite(score)]
    if not target_scores:
        return frame_scores, float("nan"), 0
    mean_score = float(np.mean(target_scores))
    return frame_scores, (0.0 if mean_score == 0.0 else mean_score), len(target_scores)


def rgb_temporal_baseline_arrays(
    pred_rgbs: Sequence[np.ndarray],
    gt_rgbs: Sequence[np.ndarray],
    valid_mask: Optional[np.ndarray] = None,
    start_frame: int = 1,
) -> Tuple[List[float], float, int]:
    """Paper §4.4 RGB temporal baseline over in-memory aligned RGB frames."""
    if not len(gt_rgbs) or len(pred_rgbs) != len(gt_rgbs):
        raise ValueError("RGB temporal baseline sequences must be nonempty and have equal lengths")
    return rgb_temporal_baseline_stream(
        pred_rgbs,
        gt_rgbs,
        valid_mask=valid_mask,
        start_frame=start_frame,
    )


def rgb_temporal_baseline(
    pred_paths: Sequence[Path],
    gt_paths: Sequence[Path],
    valid_mask: Optional[np.ndarray] = None,
    start_frame: int = 1,
) -> Tuple[List[float], float, int]:
    """Paper §4.4 RGB temporal baseline across aligned consecutive RGB files."""
    if not len(gt_paths) or len(pred_paths) != len(gt_paths):
        raise ValueError("RGB temporal baseline sequences must be nonempty and have equal lengths")
    return rgb_temporal_baseline_stream(
        (read_rgb(path) for path in pred_paths),
        (read_rgb(path) for path in gt_paths),
        valid_mask=valid_mask,
        start_frame=start_frame,
    )


def compute_perceptual_metrics(
    pred_path,
    gt_path,
    compute_lpips: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    pred_rgb = read_rgb(pred_path)
    gt_rgb = read_rgb(gt_path)
    if pred_rgb.shape != gt_rgb.shape:
        raise ValueError(
            f"Perceptual RGB shapes differ: pred={pred_rgb.shape}, gt={gt_rgb.shape}"
        )
    if valid_mask is not None:
        valid = np.asarray(valid_mask).astype(bool)
        if valid.shape != pred_rgb.shape[:2]:
            raise ValueError(
                f"Perceptual valid-mask shape {valid.shape} does not match "
                f"RGB shape {pred_rgb.shape[:2]}"
            )
        ys, xs = np.where(valid)
        if not len(xs):
            raise ValueError("Perceptual valid-mask contains no valid pixels")
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        local_valid = valid[y0:y1, x0:x1]
        pred_rgb = pred_rgb[y0:y1, x0:x1].copy()
        gt_rgb = gt_rgb[y0:y1, x0:x1].copy()
        pred_rgb[~local_valid] = 0
        gt_rgb[~local_valid] = 0
    metrics = {"ssim": ssim_rgb(pred_rgb, gt_rgb)}
    metrics["lpips"] = lpips_rgb(pred_rgb, gt_rgb) if compute_lpips else float("nan")
    return metrics


def add_appearance_args(parser) -> None:
    parser.add_argument(
        "--appearance_metrics", action="store_true",
        help="Add §4.4 RGB baselines (SSIM, RGB temporal baseline) and optional LPIPS alongside mask evaluation.",
    )
    parser.add_argument(
        "--skip_lpips", action="store_true",
        help="Skip LPIPS when computing appearance metrics (runs SSIM and RGB temporal baseline without AlexNet weights).",
    )
    parser.add_argument(
        "--appearance_device", default="auto",
        help="SSIM/LPIPS device: auto, cpu, cuda, or cuda:N (auto uses cuda:0 if available).",
    )
    parser.add_argument(
        "--appearance_roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
        help="Optional fixed GT-canvas rectangle, right/bottom exclusive; adds ROI scores to full-frame scores.",
    )


def _rectangle(mask: np.ndarray) -> tuple:
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("Appearance valid region must be a nonempty 2D rectangle")
    ys, xs = np.where(mask)
    bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    x0, y0, x1, y1 = bounds
    if np.count_nonzero(mask) != (x1 - x0) * (y1 - y0):
        raise ValueError("Appearance valid region must be rectangular; object-mask blacking is not supported")
    return bounds


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parsed = torch.device(device)
    if parsed.type not in ("cpu", "cuda"):
        raise ValueError("Appearance device must be cpu or cuda[:N]")
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for appearance metrics but is unavailable")
        index = parsed.index if parsed.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable")
        return f"cuda:{index}"
    return "cpu"


@lru_cache(maxsize=4)
def _weight_sha256(path: Path, size: int, mtime_ns: int) -> str:
    # Include file state in the cache key so replacing a checkpoint invalidates it.
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def compute_video_appearance_metrics(
    pred_paths, gt_paths, fps: float, rollout_start_frame: int = 1,
    valid_mask: Optional[np.ndarray] = None, device: str = "auto", roi=None,
    compute_lpips: bool = True,
):
    """Score aligned RGB frames without object-mask multiplication or extra resizing.

    Computes SSIM and the §4.4 RGB temporal baseline (negative MSE of consecutive
    signed RGB increments in [0, 1]), plus optional LPIPS when ``compute_lpips=True``.
    Full-frame scores exclude spatial-transform padding from both numerator and
    denominator. An optional fixed ROI adds separately named scores; it never
    changes the full-frame score region.
    """
    if not len(gt_paths) or len(pred_paths) != len(gt_paths):
        raise ValueError("Appearance sequences must be nonempty and have equal lengths")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Appearance fps must be finite and positive")
    if not isinstance(rollout_start_frame, (int, np.integer)) or not 0 <= rollout_start_frame < len(gt_paths):
        raise ValueError("Appearance rollout_start_frame must leave at least one evaluated frame")
    first_gt = read_rgb(gt_paths[0])
    height, width = first_gt.shape[:2]
    valid = np.ones((height, width), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != (height, width):
        raise ValueError("Appearance valid region shape differs from GT RGB")
    full = _rectangle(valid)
    regions = {"rgb": full}
    if roi is not None:
        if len(roi) != 4 or any(not isinstance(v, (int, np.integer)) for v in roi):
            raise ValueError("Appearance ROI must contain four integer coordinates")
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Appearance ROI must be inside the GT canvas with positive area")
        regions["rgb_roi"] = (max(x0, full[0]), max(y0, full[1]), min(x1, full[2]), min(y1, full[3]))
    min_side = 32 if compute_lpips else 11
    for bounds in regions.values():
        x0, y0, x1, y1 = bounds
        if min(x1 - x0, y1 - y0) < min_side:
            raise ValueError(
                f"Appearance region must be at least {min_side}x{min_side} after excluding padding; no implicit resizing"
            )
    device = _resolve_device(device)
    if compute_lpips:
        _lpips_model(device)  # Fail before looping if pretrained weights are unavailable.
    rows = []
    prev_pred, prev_gt = None, None
    for idx, (pred_path, gt_path) in enumerate(zip(pred_paths, gt_paths)):
        pred, gt = read_rgb(pred_path), read_rgb(gt_path)
        if pred.shape != first_gt.shape or gt.shape != first_gt.shape:
            raise ValueError(f"Appearance RGB frame {idx} does not match the GT canvas")
        row = {"frame_idx": idx, "time_sec": idx / fps}
        for prefix, (x0, y0, x1, y1) in regions.items():
            p, g = pred[y0:y1, x0:x1], gt[y0:y1, x0:x1]
            row[f"{prefix}_ssim"] = ssim_rgb(p, g, device=device)
            if compute_lpips:
                row[f"{prefix}_lpips"] = lpips_rgb(p, g, device=device)
            if prev_pred is not None and prev_gt is not None:
                row[f"{prefix}_temporal_baseline"] = rgb_increment_neg_mse(
                    p, prev_pred[y0:y1, x0:x1], g, prev_gt[y0:y1, x0:x1]
                )
            else:
                row[f"{prefix}_temporal_baseline"] = float("nan")
        prev_pred, prev_gt = pred, gt
        required_finite = [
            value for key, value in row.items()
            if idx > 0 or not key.endswith("_temporal_baseline")
        ]
        if not all(np.isfinite(v) for v in required_finite):
            raise RuntimeError(f"Non-finite appearance metric at frame {idx}")
        rows.append(row)
    summary = {}
    transition_start = max(1, int(rollout_start_frame))
    transition_rows = rows[transition_start:]
    metrics_list = ("ssim", "lpips") if compute_lpips else ("ssim",)
    for prefix in regions:
        for metric in metrics_list:
            key = f"{prefix}_{metric}"
            values = [row[key] for row in rows[rollout_start_frame:]]
            summary[f"{key}_rollout_mean"] = float(np.mean(values))
            worst = "min" if metric == "ssim" else "max"
            summary[f"{key}_rollout_{worst}"] = float(min(values) if worst == "min" else max(values))
            summary[f"{key}_final"] = rows[-1][key]
        tkey = f"{prefix}_temporal_baseline"
        tvals = [row[tkey] for row in transition_rows if np.isfinite(row[tkey])]
        if tvals:
            tmean = float(np.mean(tvals))
            summary[f"{tkey}_rollout_mean"] = 0.0 if tmean == 0.0 else tmean
            summary[f"{tkey}_rollout_min"] = float(min(tvals))
            summary[f"{tkey}_final"] = float(tvals[-1])
        else:
            summary[f"{tkey}_rollout_mean"] = float("nan")
            summary[f"{tkey}_rollout_min"] = float("nan")
            summary[f"{tkey}_final"] = float("nan")
        summary[f"{tkey}_transitions"] = len(tvals)

    packages = {name: version(name) for name in ("torch", "pytorch-msssim")}
    lpips_meta = None
    weight_sha = {}
    if compute_lpips:
        import lpips

        packages.update({name: version(name) for name in ("torchvision", "lpips")})
        lpips_meta = {"backbone": "alex", "version": "0.1", "input_range": [-1, 1]}
        weight_paths = {
            "alexnet": lpips_backbone_path(),
            "lpips_calibration": Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth",
        }
        weight_sha = {
            key: _weight_sha256(path, path.stat().st_size, path.stat().st_mtime_ns)
            for key, path in weight_paths.items()
        }
    summary["appearance"] = {
        "protocol": "rgb_appearance_v1", "device": device,
        "lpips_enabled": bool(compute_lpips),
        "regions_xyxy": {key: list(bounds) for key, bounds in regions.items()},
        "requested_roi_xyxy": list(roi) if roi is not None else None,
        "rollout_start_frame": int(rollout_start_frame),
        "evaluated_rollout_frames": len(rows) - rollout_start_frame,
        "aggregation": "frame_mean_not_object_mean",
        "color_space": "decoded_rgb_uint8_div_255_no_photometric_alignment",
        "ssim": {"window_size": 11, "window_sigma": 1.5, "data_range": 1.0,
                 "nonnegative_ssim": False, "channels": "RGB"},
        "rgb_temporal_baseline": {
            "definition": "negative_mse_consecutive_signed_rgb_increments_0_1",
            "transition_start_frame": transition_start,
            "evaluated_transitions": len(transition_rows),
        },
        "lpips": lpips_meta,
        "packages": packages,
        "weight_sha256": weight_sha,
    }
    return rows, summary
