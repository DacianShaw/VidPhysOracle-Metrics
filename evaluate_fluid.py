"""Evaluate liquid or smoke rollouts using masks and optional RGB appearance."""

import argparse
import copy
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
    object_id,
    ensure_dir,
    extract_video_frames,
    frame_name,
    load_gt_masks,
    load_gt_rgb_paths,
    load_gt_sample,
    load_masks,
    match_annotated_prediction_objects,
    object_mask_dir,
    save_json,
    write_csv,
    write_mask,
)
from metrics_fluid import (
    FLUID_KINDS,
    FLUID_METRIC_MODES,
    FLUID_METRIC_PROTOCOL,
    FLUID_TOTAL_SCORE_PROTOCOL,
    aggregate_fluid_total_scores,
    compute_fluid_sequence_metrics,
    compute_fluid_total_score,
    observation_anchors,
)
from metrics_mask import nanmean
from metrics_perceptual import add_appearance_args, compute_video_appearance_metrics
from mask_package import resolve_mask_package
from sam2_tracker import track_with_sam2
from metric_options import add_legacy_totals_argument
from spatial_align import (
    SPATIAL_PREPROCESSING_PROTOCOL,
    add_spatial_transform_args,
    build_spatial_transform,
    transform_rgb_frames,
    validate_spatial_transform_metadata,
    write_spatial_transform_artifacts,
)


def evaluate(args) -> Dict[str, Any]:
    metric_mode = getattr(args, "metric_mode", "fullmetric")
    fluid_kind = getattr(args, "fluid_kind", "unspecified")
    if fluid_kind not in FLUID_KINDS:
        raise ValueError(f"Unknown fluid kind: {fluid_kind!r}")
    appearance_enabled = getattr(args, "appearance_metrics", False)
    if getattr(args, "appearance_roi", None) is not None and not appearance_enabled:
        raise ValueError("--appearance_roi requires --appearance_metrics")
    output_dir = Path(args.output_dir).expanduser().resolve()
    ensure_dir(output_dir)
    sample = load_gt_sample(Path(args.gt_sample_dir))
    obj_ids = [object_id(obj) for obj in sample.objects]
    if len(set(obj_ids)) != len(obj_ids):
        raise ValueError(f"GT metadata contains duplicate object IDs: {obj_ids}")
    obj_names = {
        object_id(obj): (
            str(obj["name"])
            if obj.get("name") is not None and str(obj["name"]).strip()
            else f"obj_{object_id(obj):04d}"
        )
        for obj in sample.objects
    }
    if not obj_ids:
        raise ValueError("Fluid evaluation requires at least one object in GT metadata")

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
        pred_video_path = (
            pred_sample.sample_dir
            / pred_sample.metadata.get("render_video", "render.mp4")
        )
    else:
        raise ValueError("Provide --pred_video or --pred_sample_dir")

    pred_frames = extract_video_frames(pred_video_path, output_dir / "_pred_frames")
    if pred_sample is not None and (
        pred_sample.width != pred_frames.width
        or pred_sample.height != pred_frames.height
    ):
        raise ValueError(
            "Prediction sample masks and prediction video must share one native "
            "coordinate space: "
            f"sample={pred_sample.width}x{pred_sample.height}, "
            f"video={pred_frames.width}x{pred_frames.height}"
        )
    spatial_transform = build_spatial_transform(
        pred_frames.width,
        pred_frames.height,
        sample.width,
        sample.height,
        policy=getattr(args, "spatial_policy", "strict"),
        aspect_ratio_tolerance=getattr(args, "aspect_ratio_tolerance", 1e-3),
    )
    spatial_metadata = write_spatial_transform_artifacts(
        spatial_transform,
        output_dir,
    )
    valid_region = spatial_transform.valid_target_mask()
    evaluated_frames = evaluated_frame_count(
        sample.num_frames,
        sample.fps,
        pred_frames.frame_count,
        pred_frames.fps,
    )
    if pred_sample is not None:
        evaluated_frames = min(
            evaluated_frames,
            evaluated_frame_count(
                sample.num_frames,
                sample.fps,
                pred_sample.num_frames,
                pred_sample.fps,
            ),
        )
    if evaluated_frames == 0:
        raise RuntimeError("No overlapping frames between prediction and GT")
    if not 0 <= args.rollout_start_frame < evaluated_frames:
        raise ValueError("--rollout_start_frame must leave at least one evaluated frame")
    gt_rgb_paths = load_gt_rgb_paths(sample, evaluated_frames) if appearance_enabled else None

    aligned_frame_paths = align_rgb_frames_nearest(
        pred_frames.frame_paths,
        pred_frames.fps,
        sample.fps,
        evaluated_frames,
        output_dir / "aligned_frames",
    )
    transform_rgb_frames(
        aligned_frame_paths,
        spatial_transform,
        output_dir / "aligned_frames",
    )

    gt_masks = {
        obj_id: load_gt_masks(sample, obj_id, evaluated_frames, require_complete=True)
        for obj_id in obj_ids
    }
    mask_preparation = None
    generated_masks_input_dir = None
    if pred_sample is not None:
        mask_source = "annotated_prediction_sample"
        pred_masks_raw = {
            obj_id: load_gt_masks(
                pred_sample,
                pred_obj_ids_by_gt[obj_id],
                pred_sample.num_frames,
                require_complete=True,
            )
            for obj_id in obj_ids
        }
        pred_mask_fps = pred_sample.fps
    elif args.generated_masks_dir:
        generated_masks_input_dir = str(
            Path(args.generated_masks_dir).expanduser().resolve()
        )
        mask_root, mask_preparation = resolve_mask_package(
            Path(args.generated_masks_dir),
            source_video=pred_video_path,
            frame_count=pred_frames.frame_count,
            fps=pred_frames.fps,
            width=pred_frames.width,
            height=pred_frames.height,
            object_ids=obj_ids,
        )
        if (
            mask_preparation is not None
            and mask_preparation.get("semantic_type") != "fluid"
        ):
            raise ValueError(
                "Fluid evaluator requires a mask package with "
                "semantic_type='fluid'"
            )
        prepared_spatial = (
            mask_preparation.get("preparation", {}).get("spatial_transform")
            if mask_preparation is not None
            else None
        )
        if prepared_spatial is not None:
            validate_spatial_transform_metadata(
                prepared_spatial,
                spatial_transform,
                context="Fluid mask package",
            )
        mask_source = (
            "prepared_mask_package"
            if mask_preparation is not None
            else "precomputed_generated_masks"
        )
        pred_masks_raw = {
            obj_id: load_masks(
                mask_root,
                obj_id,
                pred_frames.frame_count,
                pred_frames.height,
                pred_frames.width,
                require_complete=True,
            )
            for obj_id in obj_ids
        }
        pred_mask_fps = pred_frames.fps
    else:
        mask_source = "sam2_tracking"
        if not args.sam2_checkpoint or not args.sam2_model_cfg:
            raise ValueError(
                "Provide --generated_masks_dir, or both "
                "--sam2_checkpoint and --sam2_model_cfg"
            )
        first_masks = {
            obj_id: spatial_transform.apply_target_mask_to_source(
                gt_masks[obj_id][0],
                name=f"GT first-frame prompt obj_id={obj_id}",
            )
            for obj_id in obj_ids
        }
        pred_masks_raw = track_with_sam2(
            output_dir / "_pred_frames",
            first_masks,
            checkpoint=Path(args.sam2_checkpoint),
            model_cfg=args.sam2_model_cfg,
            output_mask_dir=output_dir / "generated_masks_raw",
            prompt_mode=args.sam2_prompt,
            mask_threshold=args.mask_threshold,
        )
        mask_preparation = {
            "format": "inline_unversioned_sam2_tracking",
            "checkpoint": str(Path(args.sam2_checkpoint).expanduser().resolve()),
            "model_cfg": args.sam2_model_cfg,
            "prompt_mode": args.sam2_prompt,
            "prompt_source": "gt_first_frame_mask",
            "mask_threshold": args.mask_threshold,
        }
        pred_mask_fps = pred_frames.fps

    pred_observation_indices = nearest_source_indices(
        evaluated_frames, sample.fps, len(pred_masks_raw[obj_ids[0]]), pred_mask_fps,
    )
    pred_masks: Dict[int, List[Any]] = {}
    for obj_id in obj_ids:
        aligned = align_sequence_nearest(
            pred_masks_raw[obj_id],
            pred_mask_fps,
            sample.fps,
            evaluated_frames,
        )
        aligned = [
            spatial_transform.apply_mask(
                mask,
                name=f"prediction mask obj_id={obj_id} frame={frame_idx}",
            )
            for frame_idx, mask in enumerate(aligned)
        ]
        obj_dir = object_mask_dir(output_dir / "generated_masks", obj_id)
        for frame_idx, mask in enumerate(aligned):
            write_mask(obj_dir / frame_name(frame_idx), mask)
        pred_masks[obj_id] = aligned

    _, matched_anchors = observation_anchors(evaluated_frames, pred_observation_indices)
    per_frame_rows: List[Dict[str, Any]] = []
    object_rows: List[Dict[str, Any]] = []
    for obj_id in obj_ids:
        valid_gt_masks = [mask & valid_region for mask in gt_masks[obj_id]]
        rows, object_summary = compute_fluid_sequence_metrics(
            [mask & valid_region for mask in pred_masks[obj_id]],
            valid_gt_masks,
            sample.fps,
            rollout_start_frame=args.rollout_start_frame,
            presence_area_ratio=args.presence_area_ratio,
            presence_area_px=args.presence_area_px,
            min_component_area_ratio=args.min_component_area_ratio,
            min_component_area_px=args.min_component_area_px,
            metric_mode=metric_mode,
            pred_observation_indices=pred_observation_indices,
        )
        if getattr(args, "legacy_totals", True):
            object_summary.update(compute_fluid_total_score(
                object_summary, fluid_kind=fluid_kind,
                gt_visible_frame_count=sum(
                    bool(np.any(mask)) for mask in valid_gt_masks[args.rollout_start_frame:]
                ),
                gt_change_transition_count=sum(
                    bool(np.any(valid_gt_masks[t] ^ valid_gt_masks[matched_anchors[t]]))
                    for t in range(max(1, args.rollout_start_frame), evaluated_frames)
                    if matched_anchors[t] is not None
                ),
                full_reference_coverage=evaluated_frames == sample.num_frames,
            ))
        for row in rows:
            row["obj_id"] = obj_id
            row["object_name"] = obj_names[obj_id]
        object_summary["obj_id"] = obj_id
        object_summary["object_name"] = obj_names[obj_id]
        per_frame_rows.extend(rows)
        object_rows.append(object_summary)

    aggregate_keys = [
        "raw_iou_rollout_mean",
        "boundary_chamfer_h_rollout_mean",
        "boundary_hd95_h_rollout_mean",
        "boundary_hd95_h_rollout_max",
        "boundary_iou_d005h_rollout_mean",
        "boundary_iou_d010h_rollout_mean",
        "occupancy_fss_s02h_rollout_mean",
        "occupancy_fss_s10h_rollout_mean",
        "temporal_change_fss_s02h_rollout_mean",
        "temporal_change_fss_s10h_rollout_mean",
        "temporal_change_fss_s02h_reference_clock_rollout_mean",
        "temporal_change_fss_s10h_reference_clock_rollout_mean",
    ]
    if metric_mode == "fullmetric":
        aggregate_keys.extend([
            "raw_iou_rollout_min",
            "centroid_trajectory_error_h_mean",
            "projected_area_curve_mae",
            "peak_area_error",
            "final_area_error",
            "component_count_mae",
            "component_exact_match_rate",
            "largest_component_ratio_error",
            "object_missing_rate",
            "object_false_positive_rate",
        ])

    gt_mask_layout = str(sample.metadata.get("mask_layout") or "object_mask_dir")
    source_meta = sample.metadata.get("source_metadata")
    top_annotation_status = sample.metadata.get("annotation_status")
    if top_annotation_status is None and isinstance(source_meta, dict):
        top_annotation_status = source_meta.get("annotation_status")
    if gt_mask_layout == "single_binary":
        gt_mask_dir = str(sample.metadata["fluid_mask_dir"])
        fluid_mask_meta = sample.metadata.get("fluid_mask_metadata")
        nested_status = (
            fluid_mask_meta.get("annotation_status")
            if isinstance(fluid_mask_meta, dict)
            else None
        )
        gt_mask_annotation_status = (
            nested_status
            if nested_status is not None
            else top_annotation_status
        )
    elif gt_mask_layout == "segmentation_id":
        gt_mask_dir = str(sample.metadata.get("segmentation_dir", "segmentation"))
        gt_mask_annotation_status = top_annotation_status
    else:
        gt_mask_dir = "masks"
        gt_mask_annotation_status = top_annotation_status

    summary: Dict[str, Any] = {
        "protocol": FLUID_METRIC_PROTOCOL,
        "preprocessing_protocol": SPATIAL_PREPROCESSING_PROTOCOL,
        "metric_mode": metric_mode,
        "fluid_kind": fluid_kind,
        "gt_num_frames": sample.num_frames,
        "gt_rollout_coverage": (evaluated_frames - args.rollout_start_frame) / (sample.num_frames - args.rollout_start_frame),
        "legacy_totals_enabled": bool(getattr(args, "legacy_totals", True)),
        "gt_sample_dir": str(sample.sample_dir),
        "gt_mask_layout": gt_mask_layout,
        "gt_mask_dir": gt_mask_dir,
        "gt_mask_annotation_status": gt_mask_annotation_status,
        "pred_video": str(pred_video_path),
        "pred_sample_dir": (
            str(pred_sample.sample_dir) if pred_sample is not None else None
        ),
        "gt_fps": sample.fps,
        "pred_fps": pred_frames.fps,
        "pred_mask_fps": pred_mask_fps,
        "evaluated_frames": evaluated_frames,
        "rollout_start_frame": args.rollout_start_frame,
        "image_width": sample.width,
        "image_height": sample.height,
        "time_alignment_method": "nearest_physical_time",
        "temporal_change_intervals": "matched_prediction_observations",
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
    for key in aggregate_keys:
        summary[key] = nanmean([obj[key] for obj in object_rows if key in obj])
    if getattr(args, "legacy_totals", True):
        summary["fluid_total_score_protocol"] = copy.deepcopy(FLUID_TOTAL_SCORE_PROTOCOL)
        summary.update(aggregate_fluid_total_scores(object_rows))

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
        write_csv(
            output_dir / "per_frame_fluid_appearance.csv",
            appearance_rows, list(appearance_rows[0]),
        )

    per_frame_fields = sorted({key for row in per_frame_rows for key in row})
    write_csv(
        output_dir / "per_frame_fluid_metrics.csv",
        per_frame_rows,
        per_frame_fields,
    )
    flattened_objects = [
        {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
        for row in object_rows
    ]
    object_fields = sorted({key for row in flattened_objects for key in row})
    write_csv(
        output_dir / "per_object_fluid_metrics.csv",
        flattened_objects,
        object_fields,
    )
    save_json(
        output_dir / "sample_fluid_metrics.json",
        summary,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate paired fluid video rollouts.")
    parser.add_argument("--gt_sample_dir", required=True)
    parser.add_argument("--pred_video")
    parser.add_argument(
        "--pred_sample_dir",
        help="Annotated prediction sample; uses its masks and render video directly.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--fluid_kind", choices=FLUID_KINDS, default="unspecified",
        help="Declare liquid to enable the mask total in either mode; smoke and unspecified have no total.",
    )
    parser.add_argument(
        "--metric_mode",
        choices=FLUID_METRIC_MODES,
        default="fullmetric",
        help=(
            "fullmetric computes all fluid_2d_mask_v5 image-space fluid metrics; minimal "
            "computes Raw IoU, Boundary CD/HD95/IoU, Occupancy FSS, and "
            "Temporal Change FSS."
        ),
    )
    parser.add_argument("--generated_masks_dir")
    parser.add_argument("--sam2_checkpoint")
    parser.add_argument("--sam2_model_cfg")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    parser.add_argument("--rollout_start_frame", type=int, default=1)
    parser.add_argument("--presence_area_ratio", type=float, default=0.0001)
    parser.add_argument("--presence_area_px", type=int, default=4)
    parser.add_argument("--min_component_area_ratio", type=float, default=0.001)
    parser.add_argument("--min_component_area_px", type=int, default=4)
    add_spatial_transform_args(parser)
    add_legacy_totals_argument(parser)
    add_appearance_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate(args)
    print(f"Done. evaluated_frames={summary['evaluated_frames']}")
    print(f"Metrics written to: {Path(args.output_dir).expanduser().resolve()}")


if __name__ == "__main__":
    main()
