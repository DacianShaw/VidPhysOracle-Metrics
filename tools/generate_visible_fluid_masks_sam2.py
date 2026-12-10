"""Generate reviewable visible-fluid pseudo masks with SAM2 video propagation.

The first frame is segmented with point/box prompts from a JSON file.  The
selected SAM2 candidate is then propagated through the RGB sequence.  An
existing renderer liquid-ID mask can optionally be unioned into every frame to
preserve small exposed streams and droplets.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import ensure_dir, save_json, sorted_frame_paths
from io_utils import file_sha256
from sam2_tracker import track_with_sam2


def _load_prompt(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        prompt = json.load(handle)
    points = prompt.get("points", [])
    labels = prompt.get("labels", [])
    if len(points) != len(labels) or not points:
        raise ValueError("Prompt JSON requires equally sized non-empty points and labels")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Point labels must be 0 (background) or 1 (foreground)")
    return prompt


def _first_frame_mask(
    image_path: Path,
    checkpoint: Path,
    model_cfg: str,
    prompt: Dict[str, Any],
    device: str,
) -> tuple[np.ndarray, List[float], List[int]]:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Cannot read first RGB frame: {image_path}")
    model = build_sam2(model_cfg, str(checkpoint), device=device)
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    box_value = prompt.get("box")
    box = np.asarray(box_value, dtype=np.float32) if box_value is not None else None
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(
            point_coords=np.asarray(prompt["points"], dtype=np.float32),
            point_labels=np.asarray(prompt["labels"], dtype=np.int32),
            box=box,
            multimask_output=True,
        )
    candidate_index = int(prompt.get("candidate_index", int(np.argmax(scores))))
    if not 0 <= candidate_index < len(masks):
        raise ValueError(
            f"candidate_index={candidate_index} is outside 0..{len(masks) - 1}"
        )
    selected = np.asarray(masks[candidate_index]) > 0
    score_values = [float(value) for value in scores]
    area_values = [int(np.count_nonzero(mask > 0)) for mask in masks]
    del predictor, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected, score_values, area_values


def _renderer_union_masks(
    sample_dir: Path,
    prompt: Dict[str, Any],
    frame_count: int,
) -> List[np.ndarray] | None:
    union = prompt.get("renderer_union")
    if not union or not union.get("enabled", False):
        return None
    segmentation_dir = sample_dir / str(union.get("segmentation_dir", "frames/mask"))
    liquid_id = int(union["liquid_id"])
    paths = sorted_frame_paths(segmentation_dir)
    if len(paths) != frame_count:
        raise ValueError(
            f"Renderer mask count differs from RGB: masks={len(paths)}, rgb={frame_count}"
        )
    masks = []
    for path in paths:
        segmentation = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if segmentation is None:
            raise RuntimeError(f"Cannot read renderer segmentation: {path}")
        if segmentation.ndim == 3:
            segmentation = segmentation[:, :, 0]
        masks.append(segmentation == liquid_id)
    return masks


def _write_preview(
    image_path: Path,
    mask: np.ndarray,
    output_path: Path,
) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read preview frame: {image_path}")
    overlay = image.astype(np.float32)
    overlay[mask] = overlay[mask] * 0.45 + np.array([40, 40, 255]) * 0.55
    ensure_dir(output_path.parent)
    if not cv2.imwrite(str(output_path), np.clip(overlay, 0, 255).astype(np.uint8)):
        raise RuntimeError(f"Cannot write fluid mask preview: {output_path}")


def generate(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    sample_dir = Path(args.sample_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    prompt_path = Path(args.prompt_json).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    preview_dir = Path(args.preview_dir).expanduser().resolve()
    rgb_paths = sorted_frame_paths(sample_dir / "frames" / "rgb")
    if not rgb_paths:
        raise ValueError(f"No RGB frames found in {sample_dir / 'frames' / 'rgb'}")
    prompt = _load_prompt(prompt_path)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not visible to PyTorch")

    first_mask, candidate_scores, candidate_areas = _first_frame_mask(
        rgb_paths[0], checkpoint, args.model_cfg, prompt, device
    )
    renderer_masks = _renderer_union_masks(sample_dir, prompt, len(rgb_paths))

    with tempfile.TemporaryDirectory(prefix="fluid_sam2_") as temp_dir:
        tracked = track_with_sam2(
            sample_dir / "frames" / "rgb",
            {1: first_mask},
            checkpoint=checkpoint,
            model_cfg=args.model_cfg,
            output_mask_dir=Path(temp_dir) / "raw_masks",
            prompt_mode="mask",
            mask_threshold=args.mask_threshold,
            device=device,
        )[1]

    if renderer_masks is not None:
        tracked = [
            sam_mask | renderer_mask
            for sam_mask, renderer_mask in zip(tracked, renderer_masks)
        ]

    ensure_dir(output_dir)
    for frame_idx, mask in enumerate(tracked):
        path = output_dir / f"frame_{frame_idx:04d}.png"
        if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
            raise RuntimeError(f"Cannot write fluid mask: {path}")

    preview_indices = sorted({
        0,
        len(rgb_paths) // 4,
        len(rgb_paths) // 2,
        3 * len(rgb_paths) // 4,
        len(rgb_paths) - 1,
    })
    for frame_idx in preview_indices:
        _write_preview(
            rgb_paths[frame_idx],
            tracked[frame_idx],
            preview_dir / f"frame_{frame_idx:04d}.jpg",
        )

    areas = [int(np.count_nonzero(mask)) for mask in tracked]
    metadata = {
        "format": "visible_fluid_pseudo_mask_v1",
        "source": "sam2.1_prompted_video_propagation",
        "sample_dir": str(sample_dir),
        "rgb_dir": "frames/rgb",
        "output_dir": str(output_dir),
        "frame_count": len(tracked),
        "width": int(tracked[0].shape[1]),
        "height": int(tracked[0].shape[0]),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "model_cfg": args.model_cfg,
        "device": device,
        "prompt_json": str(prompt_path),
        "prompt": prompt,
        "candidate_scores": candidate_scores,
        "candidate_areas_px": candidate_areas,
        "selected_candidate_index": int(
            prompt.get("candidate_index", int(np.argmax(candidate_scores)))
        ),
        "mask_threshold": args.mask_threshold,
        "renderer_union_enabled": renderer_masks is not None,
        "area_px_min": min(areas),
        "area_px_max": max(areas),
        "area_px_per_frame": areas,
        "annotation_status": "pseudo_gt_requires_visual_review",
    }
    save_json(output_dir / "metadata.json", metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate visible-fluid pseudo masks with prompted SAM2 propagation."
    )
    parser.add_argument("--sample_dir", required=True)
    parser.add_argument("--prompt_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--preview_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--model_cfg",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metadata = generate(args)
    print(
        f"Done. frames={metadata['frame_count']} "
        f"area_px=[{metadata['area_px_min']}, {metadata['area_px_max']}]"
    )
    print(f"Masks written to: {metadata['output_dir']}")


if __name__ == "__main__":
    main()
