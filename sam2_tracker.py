from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from io_utils import ensure_dir, object_mask_dir, sorted_frame_paths, write_mask
from metrics_mask import mask_bbox


def _first_frame_shape(frames_dir: Path):
    first = cv2.imread(str(sorted_frame_paths(frames_dir)[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot read first frame in {frames_dir}")
    return first.shape[:2]


def _prepare_sam2_frames(frames_dir: Path, output_dir: Path) -> List[Path]:
    """SAM2 video predictor expects a directory of JPEG frames."""
    ensure_dir(output_dir)
    source_paths = sorted_frame_paths(frames_dir)
    if not source_paths:
        raise RuntimeError(f"No RGB frames found in {frames_dir}")

    jpg_paths = []
    for idx, src_path in enumerate(source_paths):
        dst_path = output_dir / f"{idx:06d}.jpg"
        image = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read frame for SAM2: {src_path}")
        if not cv2.imwrite(str(dst_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise RuntimeError(f"Cannot write SAM2 JPEG frame: {dst_path}")
        jpg_paths.append(dst_path)
    return jpg_paths


def track_with_sam2(
    frames_dir: Path,
    first_frame_masks: Dict[int, np.ndarray],
    checkpoint: Path,
    model_cfg: str,
    output_mask_dir: Path,
    prompt_mode: str = "mask",
    mask_threshold: float = 0.0,
    device: str = None,
) -> Dict[int, List[np.ndarray]]:
    if isinstance(mask_threshold, (bool, np.bool_)) or not np.isfinite(mask_threshold):
        raise ValueError(f"mask_threshold must be finite, got {mask_threshold!r}")
    if not first_frame_masks or any(not np.any(mask) for mask in first_frame_masks.values()):
        raise ValueError(
            "SAM2 first-frame tracking requires a nonempty prompt for every object. "
            "For objects appearing later (including smoke), supply a complete precomputed mask sequence."
        )
    try:
        import torch
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise RuntimeError("SAM2 mask extraction requested, but sam2 is not installed.") from exc

    ensure_dir(output_mask_dir)
    sam2_frames_dir = output_mask_dir.parent / "_sam2_jpg_frames"
    frame_paths = _prepare_sam2_frames(frames_dir, sam2_frames_dir)
    height, width = _first_frame_shape(sam2_frames_dir)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not visible to PyTorch")
    if device not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported SAM2 device: {device}")
    predictor = build_sam2_video_predictor(
        config_file=model_cfg,
        ckpt_path=str(checkpoint),
        device=device,
    )

    # Keep FP32 inference without BF16 autocast to avoid CUBLAS_STATUS_INVALID_VALUE
    # on some CUDA runtimes.
    frame_results: Dict[int, Dict[int, np.ndarray]] = {}

    with torch.inference_mode():
        state = predictor.init_state(str(sam2_frames_dir))

        for obj_id, mask in first_frame_masks.items():
            mask = mask.astype(bool)
            if prompt_mode == "mask":
                if not hasattr(predictor, "add_new_mask"):
                    raise RuntimeError(
                        "This SAM2 predictor does not expose add_new_mask(). "
                        "Use --sam2_prompt box for a box-prompt approximation."
                    )
                predictor.add_new_mask(
                    state,
                    frame_idx=0,
                    obj_id=int(obj_id),
                    mask=mask.astype(np.uint8),
                )
            elif prompt_mode == "box":
                bbox = mask_bbox(mask)
                if bbox is None:
                    raise ValueError(f"Cannot build box prompt from empty first-frame mask for obj_id={obj_id}")
                predictor.add_new_points_or_box(
                    state,
                    frame_idx=0,
                    obj_id=int(obj_id),
                    box=np.array(bbox, dtype=np.float32),
                )
            else:
                raise ValueError(f"Unknown SAM2 prompt mode: {prompt_mode}")

        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
            frame_key = int(out_frame_idx)
            if frame_key in frame_results:
                raise RuntimeError(f"SAM2 propagation returned duplicate outputs for frame {frame_key}")
            if len(out_obj_ids) != len(out_mask_logits):
                raise RuntimeError(
                    f"SAM2 propagation returned {len(out_obj_ids)} object IDs but "
                    f"{len(out_mask_logits)} mask logits at frame {frame_key}"
                )
            frame_results[frame_key] = {}
            for i, obj_id in enumerate(out_obj_ids):
                obj_key = int(obj_id)
                if obj_key in frame_results[frame_key]:
                    raise RuntimeError(
                        f"SAM2 propagation returned duplicate output for obj_id={obj_key} "
                        f"at frame {frame_key}"
                    )
                raw_logits = out_mask_logits[i]
                if hasattr(raw_logits, "detach"):
                    raw_logits = raw_logits.detach().cpu().numpy()
                elif hasattr(raw_logits, "cpu"):
                    raw_logits = raw_logits.cpu().numpy()
                logits = np.asarray(raw_logits)
                while logits.ndim > 2 and logits.shape[0] == 1:
                    logits = logits[0]
                if logits.shape != (height, width):
                    raise RuntimeError(
                        f"SAM2 propagation returned shape {logits.shape} for obj_id={obj_key} "
                        f"at frame {frame_key}; expected {(height, width)}"
                    )
                if not np.all(np.isfinite(logits)):
                    raise RuntimeError(
                        f"SAM2 propagation returned non-finite mask logits for obj_id={obj_key} "
                        f"at frame {frame_key}"
                    )
                frame_results[frame_key][obj_key] = (logits > mask_threshold).astype(bool)

    masks_by_obj: Dict[int, List[np.ndarray]] = {}
    for obj_id in first_frame_masks:
        obj_masks = []
        obj_dir = object_mask_dir(output_mask_dir, obj_id)
        ensure_dir(obj_dir)
        for frame_idx in range(len(frame_paths)):
            frame_dict = frame_results.get(frame_idx)
            if frame_dict is None or int(obj_id) not in frame_dict:
                raise RuntimeError(
                    f"SAM2 propagation omitted output for obj_id={int(obj_id)} at frame {frame_idx}"
                )
            mask = frame_dict[int(obj_id)]
            if mask.shape != (height, width):
                raise RuntimeError(
                    f"SAM2 propagation returned shape {mask.shape} for obj_id={int(obj_id)} "
                    f"at frame {frame_idx}; expected {(height, width)}"
                )
            obj_masks.append(mask)
            write_mask(obj_dir / f"{frame_idx:06d}.png", mask)
        masks_by_obj[int(obj_id)] = obj_masks

    return masks_by_obj
