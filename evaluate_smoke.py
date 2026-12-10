"""Evaluate smoke rollouts: renderer opacity reference, binary support prediction."""

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frame_align import (
    align_rgb_frames_nearest,
    align_sequence_nearest,
    evaluated_frame_count,
    nearest_source_indices,
)
from io_utils import (
    ensure_dir,
    extract_video_frames,
    frame_name,
    load_gt_masks,
    load_gt_occluders,
    load_gt_opacity,
    load_gt_rgb_paths,
    load_gt_sample,
    load_json,
    load_masks,
    match_annotated_prediction_objects,
    object_id,
    object_mask_dir,
    save_json,
    write_csv,
    write_mask,
)
from mask_package import resolve_mask_package
from metrics_mask import nanmean
from metrics_perceptual import add_appearance_args, compute_video_appearance_metrics
from metrics_smoke import (
    SMOKE_METRIC_PROTOCOL,
    SMOKE_OBSERVER_THRESHOLD,
    SMOKE_OPACITY_FLOOR,
    SMOKE_PRINCIPAL_THRESHOLD,
    SMOKE_SPREAD_ONSET_RATIO,
    SMOKE_SUPPORT_THRESHOLDS,
    compute_smoke_sequence_metrics,
    validate_thresholds,
)
from sam2_tracker import track_with_sam2
from spatial_align import (
    SPATIAL_PREPROCESSING_PROTOCOL,
    add_spatial_transform_args,
    build_spatial_transform,
    transform_rgb_frames,
    validate_spatial_transform_metadata,
    write_spatial_transform_artifacts,
)


def _declared_opacity_pass(sample) -> Dict[str, Any]:
    relative = sample.metadata.get("opacity_pass_metadata")
    if not relative:
        return None
    path = sample.sample_dir / str(relative)
    if not path.exists():
        return None
    metadata = load_json(path)
    return metadata.get("mask", metadata)


def evaluate(args) -> Dict[str, Any]:
    thresholds = validate_thresholds(args.support_thresholds)
    appearance_enabled = getattr(args, "appearance_metrics", False)
    if getattr(args, "appearance_roi", None) is not None and not appearance_enabled:
        raise ValueError("--appearance_roi requires --appearance_metrics")
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_dir(output_dir)
    sample = load_gt_sample(Path(args.gt_sample_dir))
    obj_ids = [object_id(obj) for obj in sample.objects]
    if len(obj_ids) != 1:
        raise ValueError("Smoke evaluation requires exactly one declared smoke object in GT metadata")
    obj_id = obj_ids[0]
    raw_name = sample.objects[0].get("name")
    obj_name = str(raw_name) if raw_name is not None and str(raw_name).strip() else f"obj_{obj_id:04d}"

    pred_sample_dir = getattr(args, "pred_sample_dir", None)
    pred_sample = load_gt_sample(Path(pred_sample_dir)) if pred_sample_dir else None
    if pred_sample is not None and args.generated_masks_dir:
        raise ValueError("--pred_sample_dir cannot be combined with --generated_masks_dir")
    if pred_sample is not None and args.pred_video:
        raise ValueError("--pred_sample_dir cannot be combined with --pred_video; use one prediction source")
    pred_obj_ids_by_gt = (
        match_annotated_prediction_objects(sample.objects, pred_sample.objects)
        if pred_sample is not None
        else None
    )

    if args.pred_video:
        pred_video_path = Path(args.pred_video).expanduser().resolve()
    elif pred_sample is not None:
        pred_video_path = pred_sample.sample_dir / pred_sample.metadata.get("render_video", "render.mp4")
    else:
        raise ValueError("Provide --pred_video or --pred_sample_dir")

    pred_frames = extract_video_frames(pred_video_path, output_dir / "_pred_frames")
    if pred_sample is not None and (
        pred_sample.width != pred_frames.width or pred_sample.height != pred_frames.height
    ):
        raise ValueError(
            "Prediction sample masks and prediction video must share one native "
            f"coordinate space: sample={pred_sample.width}x{pred_sample.height}, "
            f"video={pred_frames.width}x{pred_frames.height}"
        )
    spatial_transform = build_spatial_transform(
        pred_frames.width, pred_frames.height, sample.width, sample.height,
        policy=getattr(args, "spatial_policy", "strict"),
        aspect_ratio_tolerance=getattr(args, "aspect_ratio_tolerance", 1e-3),
    )
    spatial_metadata = write_spatial_transform_artifacts(spatial_transform, output_dir)
    valid_region = spatial_transform.valid_target_mask()
    evaluated_frames = evaluated_frame_count(
        sample.num_frames, sample.fps, pred_frames.frame_count, pred_frames.fps,
    )
    if pred_sample is not None:
        evaluated_frames = min(evaluated_frames, evaluated_frame_count(
            sample.num_frames, sample.fps, pred_sample.num_frames, pred_sample.fps,
        ))
    if evaluated_frames == 0:
        raise RuntimeError("No overlapping frames between prediction and GT")
    if not 0 <= args.rollout_start_frame < evaluated_frames:
        raise ValueError("--rollout_start_frame must leave at least one evaluated frame")
    gt_rgb_paths = load_gt_rgb_paths(sample, evaluated_frames) if appearance_enabled else None

    aligned_frame_paths = align_rgb_frames_nearest(
        pred_frames.frame_paths, pred_frames.fps, sample.fps, evaluated_frames,
        output_dir / "aligned_frames",
    )
    transform_rgb_frames(aligned_frame_paths, spatial_transform, output_dir / "aligned_frames")

    gt_alpha = load_gt_opacity(sample, evaluated_frames, floor=args.opacity_floor)
    occluder_dirs = [] if args.ignore_occluders else [
        str(d) for d in sample.metadata.get("smoke_occluder_opacity_dirs", [])
    ]
    if occluder_dirs:
        occluded = load_gt_occluders(sample, evaluated_frames, threshold=args.occluder_threshold)
    else:
        occluded = [np.zeros((sample.height, sample.width), dtype=bool) for _ in range(evaluated_frames)]
    mask_preparation = None
    generated_masks_input_dir = None
    if pred_sample is not None:
        mask_source = "annotated_prediction_sample"
        pred_obj_id = pred_obj_ids_by_gt[obj_id]
        pred_masks_raw = {obj_id: load_gt_masks(
            pred_sample, pred_obj_id, pred_sample.num_frames, require_complete=True,
        )}
        pred_mask_fps = pred_sample.fps
    elif args.generated_masks_dir:
        generated_masks_input_dir = str(Path(args.generated_masks_dir).expanduser().resolve())
        mask_root, mask_preparation = resolve_mask_package(
            Path(args.generated_masks_dir),
            source_video=pred_video_path,
            frame_count=pred_frames.frame_count,
            fps=pred_frames.fps,
            width=pred_frames.width,
            height=pred_frames.height,
            object_ids=[obj_id],
        )
        if (
            mask_preparation is not None
            and mask_preparation.get("semantic_type") not in ("fluid", "smoke")
        ):
            raise ValueError("Smoke evaluator requires a mask package with semantic_type 'fluid' or 'smoke'")
        prepared_spatial = (
            mask_preparation.get("preparation", {}).get("spatial_transform")
            if mask_preparation is not None else None
        )
        if prepared_spatial is not None:
            validate_spatial_transform_metadata(
                prepared_spatial, spatial_transform, context="Smoke mask package",
            )
        mask_source = "prepared_mask_package" if mask_preparation is not None else "precomputed_generated_masks"
        pred_masks_raw = {obj_id: load_masks(
            mask_root, obj_id, pred_frames.frame_count, pred_frames.height, pred_frames.width,
            require_complete=True,
        )}
        pred_mask_fps = pred_frames.fps
    else:
        mask_source = "sam2_tracking"
        if not args.sam2_checkpoint or not args.sam2_model_cfg:
            raise ValueError("Provide --generated_masks_dir, or both --sam2_checkpoint and --sam2_model_cfg")
        prompt = (gt_alpha[0] > args.sam2_prompt_threshold) & valid_region & ~occluded[0]
        if not np.any(prompt):
            raise ValueError(
                "Observable GT opacity level set at the prompt threshold is empty on frame 0; "
                "supply precomputed masks for initially invisible or occluded smoke"
            )
        first_masks = {
            obj_id: spatial_transform.apply_target_mask_to_source(
                prompt, name=f"GT frame-0 opacity level set obj_id={obj_id}",
            )
        }
        pred_masks_raw = track_with_sam2(
            output_dir / "_pred_frames", first_masks,
            checkpoint=Path(args.sam2_checkpoint), model_cfg=args.sam2_model_cfg,
            output_mask_dir=output_dir / "generated_masks_raw",
            prompt_mode=args.sam2_prompt, mask_threshold=args.mask_threshold,
        )
        mask_preparation = {
            "format": "inline_unversioned_sam2_tracking",
            "checkpoint": str(Path(args.sam2_checkpoint).expanduser().resolve()),
            "model_cfg": args.sam2_model_cfg,
            "prompt_mode": args.sam2_prompt,
            "prompt_source": "gt_frame0_opacity_level_set",
            "prompt_threshold": args.sam2_prompt_threshold,
            "mask_threshold": args.mask_threshold,
        }
        pred_mask_fps = pred_frames.fps

    pred_observation_indices = nearest_source_indices(
        evaluated_frames, sample.fps, len(pred_masks_raw[obj_id]), pred_mask_fps,
    )
    aligned = align_sequence_nearest(pred_masks_raw[obj_id], pred_mask_fps, sample.fps, evaluated_frames)
    aligned = [
        spatial_transform.apply_mask(mask, name=f"prediction mask obj_id={obj_id} frame={frame_idx}")
        for frame_idx, mask in enumerate(aligned)
    ]
    obj_dir = object_mask_dir(output_dir / "generated_masks", obj_id)
    for frame_idx, mask in enumerate(aligned):
        write_mask(obj_dir / frame_name(frame_idx), mask)

    observable = [valid_region & ~occluded[t] for t in range(evaluated_frames)]
    rows, object_summary = compute_smoke_sequence_metrics(
        aligned,
        gt_alpha,
        sample.fps,
        rollout_start_frame=args.rollout_start_frame,
        support_thresholds=thresholds,
        principal_threshold=args.principal_threshold,
        onset_ratio=args.spread_onset_ratio,
        presence_area_ratio=args.presence_area_ratio,
        presence_area_px=args.presence_area_px,
        min_component_area_ratio=args.min_component_area_ratio,
        min_component_area_px=args.min_component_area_px,
        pred_observation_indices=pred_observation_indices,
        include_total_score=getattr(args, "smoke_total", False),
        full_reference_coverage=evaluated_frames == sample.num_frames,
        valid_masks=observable,
    )
    for row in rows:
        row["obj_id"] = obj_id
        row["object_name"] = obj_name
    object_summary["obj_id"] = obj_id
    object_summary["object_name"] = obj_name
    object_rows: List[Dict[str, Any]] = [object_summary]

    summary: Dict[str, Any] = {
        "protocol": SMOKE_METRIC_PROTOCOL,
        "preprocessing_protocol": SPATIAL_PREPROCESSING_PROTOCOL,
        "fluid_kind": "smoke",
        "prediction_observer": "binary_visible_support",
        "support_thresholds": list(thresholds),
        "principal_threshold": float(args.principal_threshold),
        "opacity_floor": float(args.opacity_floor),
        "declared_opacity_pass": _declared_opacity_pass(sample),
        "spread_onset_ratio": float(args.spread_onset_ratio),
        "occluder_opacity_dirs": occluder_dirs,
        "occluder_threshold": float(args.occluder_threshold),
        "occluded_fraction_mean": float(np.mean([mask.mean() for mask in occluded])),
        "gt_num_frames": sample.num_frames,
        "gt_rollout_coverage": (evaluated_frames - args.rollout_start_frame) / (sample.num_frames - args.rollout_start_frame),
        "gt_sample_dir": str(sample.sample_dir),
        "pred_video": str(pred_video_path),
        "pred_sample_dir": str(pred_sample.sample_dir) if pred_sample is not None else None,
        "gt_fps": sample.fps,
        "pred_fps": pred_frames.fps,
        "pred_mask_fps": pred_mask_fps,
        "evaluated_frames": evaluated_frames,
        "rollout_start_frame": args.rollout_start_frame,
        "image_width": sample.width,
        "image_height": sample.height,
        "time_alignment_method": "nearest_physical_time",
        "temporal_change_intervals": "matched_prediction_observations",
        "temporal_change_visibility": "common_observable_endpoints",
        "pred_new_observation_frame_count": 1 + sum(
            later != earlier
            for earlier, later in zip(pred_observation_indices, pred_observation_indices[1:])
        ),
        "spatial_transform": spatial_metadata,
        "mask_source": mask_source,
        "generated_masks_input_dir": generated_masks_input_dir,
        "mask_preparation": mask_preparation,
        "presence_area_ratio": args.presence_area_ratio,
        "presence_area_px": args.presence_area_px,
        "min_component_area_ratio": args.min_component_area_ratio,
        "min_component_area_px": args.min_component_area_px,
        "objects": object_rows,
    }
    for key, value in object_summary.items():
        if isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and key not in summary:
            summary[key] = nanmean([obj[key] for obj in object_rows if key in obj])

    # Smoke has exactly one declared object. Preserve the complete total record,
    # including False/null/reason/protocol values skipped by numeric aggregation.
    if getattr(args, "smoke_total", False):
        summary.update({key: value for key, value in object_summary.items() if key.startswith("smoke_")})

    summary["appearance_enabled"] = appearance_enabled
    if appearance_enabled:
        appearance_rows, appearance_summary = compute_video_appearance_metrics(
            aligned_frame_paths, gt_rgb_paths, sample.fps,
            rollout_start_frame=args.rollout_start_frame,
            valid_mask=valid_region,
            device=getattr(args, "appearance_device", "auto"),
            roi=getattr(args, "appearance_roi", None),
            compute_lpips=not getattr(args, "skip_lpips", False),
        )
        summary.update(appearance_summary)
        write_csv(output_dir / "per_frame_smoke_appearance.csv", appearance_rows, list(appearance_rows[0]))

    write_csv(output_dir / "per_frame_smoke_metrics.csv", rows, sorted({key for row in rows for key in row}))
    flattened = [
        {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
        for row in object_rows
    ]
    write_csv(output_dir / "per_object_smoke_metrics.csv", flattened, sorted({key for row in flattened for key in row}))
    save_json(output_dir / "sample_smoke_metrics.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a smoke rollout: renderer opacity reference, binary support prediction."
    )
    parser.add_argument("--gt_sample_dir", required=True)
    parser.add_argument("--pred_video")
    parser.add_argument("--pred_sample_dir", help="Annotated prediction sample with binary smoke masks and render video.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--smoke_total", action="store_true",
        help="Add the 0-100 smoke Unified Physical Consistency Score (smoke_support_total_v2); keep all diagnostics. See docs/smoke_metrics.md.",
    )
    parser.add_argument("--generated_masks_dir")
    parser.add_argument("--sam2_checkpoint")
    parser.add_argument("--sam2_model_cfg")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument(
        "--sam2_prompt_threshold", type=float, default=SMOKE_OBSERVER_THRESHOLD,
        help="GT opacity level set used as the frame-0 SAM2 prompt (default: 0.25, independent of overrides to --principal_threshold).",
    )
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    parser.add_argument(
        "--support_thresholds", type=float, nargs="+", default=list(SMOKE_SUPPORT_THRESHOLDS),
        help="Reference opacity level sets compared with the binary prediction.",
    )
    parser.add_argument(
        "--principal_threshold", type=float, default=SMOKE_PRINCIPAL_THRESHOLD,
        help="Level set whose scores are exported without suffix; must be one of --support_thresholds.",
    )
    parser.add_argument(
        "--opacity_floor", type=float, default=SMOKE_OPACITY_FLOOR,
        help="Opacity values below this floor are zero (renderer truncation floor).",
    )
    parser.add_argument("--spread_onset_ratio", type=float, default=SMOKE_SPREAD_ONSET_RATIO)
    parser.add_argument(
        "--occluder_threshold", type=float, default=0.5,
        help="Pixels where a declared opaque-actor pass exceeds this are excluded on both sides.",
    )
    parser.add_argument("--ignore_occluders", action="store_true", help="Do not apply declared occluder passes.")
    parser.add_argument("--rollout_start_frame", type=int, default=1)
    parser.add_argument("--presence_area_ratio", type=float, default=0.0001)
    parser.add_argument("--presence_area_px", type=int, default=4)
    parser.add_argument("--min_component_area_ratio", type=float, default=0.001)
    parser.add_argument("--min_component_area_px", type=int, default=4)
    add_spatial_transform_args(parser)
    add_appearance_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate(args)
    print(f"Done. evaluated_frames={summary['evaluated_frames']}")
    print(f"Metrics written to: {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
