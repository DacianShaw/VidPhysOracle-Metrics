"""Prepare a versioned prediction-mask package for fluid evaluation."""

import argparse
import hashlib
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from io_utils import (
    file_sha256,
    object_id,
    ensure_dir,
    extract_video_frames,
    frame_name,
    load_gt_masks,
    load_gt_sample,
    object_mask_dir,
    save_json,
    write_mask,
)
from mask_package import MASK_PACKAGE_FORMAT
from sam2_tracker import track_with_sam2
from spatial_align import (
    add_spatial_transform_args,
    build_spatial_transform,
    write_spatial_transform_artifacts,
)


def _require_empty_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"Mask-package output directory is not empty: {path}. "
            "Choose a new directory to avoid mixing frames from different runs."
        )
    ensure_dir(path)


def _preview_indices(frame_count: int) -> List[int]:
    return sorted({
        0,
        frame_count // 4,
        frame_count // 2,
        3 * frame_count // 4,
        frame_count - 1,
    })


def _write_qc_preview(
    frame_path: Path,
    masks_by_obj: Dict[int, List[np.ndarray]],
    frame_idx: int,
    output_path: Path,
) -> None:
    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read prediction frame for QC: {frame_path}")
    overlay = image.astype(np.float32)
    colors = [
        np.array([40, 40, 255], dtype=np.float32),
        np.array([40, 220, 40], dtype=np.float32),
        np.array([255, 120, 40], dtype=np.float32),
    ]
    for position, obj_id in enumerate(sorted(masks_by_obj)):
        mask = masks_by_obj[obj_id][frame_idx].astype(bool)
        color = colors[position % len(colors)]
        overlay[mask] = overlay[mask] * 0.45 + color * 0.55
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, tuple(float(v) for v in color), 2)
    ensure_dir(output_path.parent)
    if not cv2.imwrite(str(output_path), np.clip(overlay, 0, 255).astype(np.uint8)):
        raise RuntimeError(f"Cannot write mask QC preview: {output_path}")


def prepare(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    gt_sample_dir = Path(args.gt_sample_dir).expanduser().resolve()
    pred_video = Path(args.pred_video).expanduser().resolve()
    checkpoint = Path(args.sam2_checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    _require_empty_output_dir(output_dir)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not visible to PyTorch")
    sample = load_gt_sample(gt_sample_dir)
    objects = [
        {
            "obj_id": object_id(obj),
            "name": (
                str(obj["name"])
                if obj.get("name") is not None and str(obj["name"]).strip()
                else f"obj_{object_id(obj):04d}"
            ),
        }
        for obj in sample.objects
    ]
    if not objects:
        raise ValueError("Fluid mask preparation requires at least one GT object")

    with tempfile.TemporaryDirectory(prefix="fluid_mask_preparation_") as temp_dir:
        temp_root = Path(temp_dir)
        pred_frames = extract_video_frames(pred_video, temp_root / "pred_frames")
        spatial_transform = build_spatial_transform(
            pred_frames.width,
            pred_frames.height,
            sample.width,
            sample.height,
            policy=args.spatial_policy,
            aspect_ratio_tolerance=args.aspect_ratio_tolerance,
        )
        spatial_metadata = write_spatial_transform_artifacts(
            spatial_transform,
            output_dir / "prompt_alignment",
        )
        first_masks = {
            obj["obj_id"]: spatial_transform.apply_target_mask_to_source(
                load_gt_masks(sample, obj["obj_id"], 1, require_complete=True)[0],
                name=f"GT first-frame prompt obj_id={obj['obj_id']}",
            )
            for obj in objects
        }
        tracked = track_with_sam2(
            temp_root / "pred_frames",
            first_masks,
            checkpoint=checkpoint,
            model_cfg=args.sam2_model_cfg,
            output_mask_dir=temp_root / "raw_masks",
            prompt_mode=args.sam2_prompt,
            mask_threshold=args.mask_threshold,
            device=args.device,
        )

        masks_root = output_dir / "masks"
        for obj_id, masks in tracked.items():
            obj_dir = object_mask_dir(masks_root, obj_id)
            for frame_idx, mask in enumerate(masks):
                write_mask(obj_dir / frame_name(frame_idx), mask)

        qc_indices = _preview_indices(pred_frames.frame_count)
        for frame_idx in qc_indices:
            _write_qc_preview(
                pred_frames.frame_paths[frame_idx],
                tracked,
                frame_idx,
                output_dir / "qc" / f"frame_{frame_idx:04d}.jpg",
            )

        prompt_objects = []
        for obj in objects:
            mask = first_masks[obj["obj_id"]]
            prompt_objects.append({
                **obj,
                "first_frame_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "first_frame_area_px": int(np.count_nonzero(mask)),
            })
        source_video = {
            "path": str(pred_video),
            "sha256": file_sha256(pred_video),
            "frame_count": pred_frames.frame_count,
            "fps": pred_frames.fps,
            "width": pred_frames.width,
            "height": pred_frames.height,
        }

    metadata = {
        "format": MASK_PACKAGE_FORMAT,
        "package_dir": str(output_dir),
        "semantic_type": "fluid",
        "annotation_status": "automatic_prediction_mask_requires_visual_review",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": source_video,
        "mask_sequence": {
            "root": "masks",
            "frame_pattern": "obj_{obj_id:04d}/{frame_idx:06d}.png",
            "coordinate_space": "source_video_pixels",
            "frame_count": source_video["frame_count"],
            "fps": source_video["fps"],
            "width": source_video["width"],
            "height": source_video["height"],
        },
        "objects": objects,
        "preparation": {
            "method": "sam2_tracking",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
            "model_cfg": args.sam2_model_cfg,
            "device": args.device,
            "prompt_mode": args.sam2_prompt,
            "prompt_source": "gt_first_frame_mask",
            "prompt_gt_sample_dir": str(gt_sample_dir),
            "prompt_objects": prompt_objects,
            "mask_threshold": args.mask_threshold,
            "spatial_transform": spatial_metadata,
        },
        "qc": {
            "directory": "qc",
            "frame_indices": qc_indices,
            "overlay": "red foreground tint with object contour",
        },
    }
    save_json(output_dir / "manifest.json", metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare cached prediction masks and provenance for fluid evaluation."
    )
    parser.add_argument("--gt_sample_dir", required=True)
    parser.add_argument("--pred_video", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sam2_checkpoint", required=True)
    parser.add_argument(
        "--sam2_model_cfg",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    add_spatial_transform_args(parser)
    return parser


def main() -> None:
    metadata = prepare(build_parser().parse_args())
    source = metadata["source_video"]
    print(
        f"Done. frames={source['frame_count']} fps={source['fps']:.6f} "
        f"size={source['width']}x{source['height']}"
    )
    print(f"Mask package written to: {metadata['package_dir']}")


if __name__ == "__main__":
    main()
