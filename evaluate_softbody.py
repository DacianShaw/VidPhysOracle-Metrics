"""Evaluate paired soft-body video rollouts using 2D mask metrics."""

import argparse
from pathlib import Path
from typing import Any, Dict, List

from frame_align import align_rgb_frames_nearest, align_sequence_nearest, evaluated_frame_count
from io_utils import (
    object_id,
    require_complete_mask_sequence,
    ensure_dir,
    extract_video_frames,
    frame_name,
    load_gt_masks,
    load_gt_rgb_paths,
    load_gt_sample,
    load_json,
    load_masks,
    match_annotated_prediction_objects,
    object_mask_dir,
    save_json,
    write_csv,
    write_mask,
)
from metrics_mask import nanmean
from metrics_perceptual import add_appearance_args, compute_video_appearance_metrics
from metrics_softbody import (
    SOFTBODY_EVALUATION_PROTOCOL,
    SOFTBODY_FULL_AGGREGATE_KEYS,
    SOFTBODY_LEGACY_SCORE_KEYS,
    SOFTBODY_METRIC_MODES,
    SOFTBODY_MINIMAL_AGGREGATE_KEYS,
    SOFTBODY_TOTAL_SCORE_PROTOCOL,
    aggregate_softbody_total_scores,
    compute_softbody_sequence_metrics,
    match_annotated_events,
    summarize_events,
)
from sam2_tracker import track_with_sam2
from metric_options import add_legacy_totals_argument
from spatial_align import (
    SPATIAL_PREPROCESSING_PROTOCOL,
    add_spatial_transform_args,
    build_spatial_transform,
    transform_rgb_frames,
    write_spatial_transform_artifacts,
)


def _load_event_file(path: str) -> List[Dict[str, Any]]:
    payload = load_json(Path(path))
    if isinstance(payload, list):
        return payload
    if "events" in payload and isinstance(payload["events"], list):
        return payload["events"]
    raise ValueError(f"Expected a JSON list or {{'events': [...]}} in {path}")


def evaluate(args) -> Dict[str, Any]:
    metric_mode = getattr(args, "metric_mode", "fullmetric")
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
        raise ValueError("Soft-body evaluation requires at least one object in GT metadata")

    pred_sample_dir = getattr(args, "pred_sample_dir", None)
    pred_sample = load_gt_sample(Path(pred_sample_dir)) if pred_sample_dir else None
    has_sam2_checkpoint = bool(args.sam2_checkpoint)
    has_sam2_config = bool(args.sam2_model_cfg)
    if has_sam2_checkpoint != has_sam2_config:
        raise ValueError("Provide both --sam2_checkpoint and --sam2_model_cfg, or neither")
    has_sam2 = has_sam2_checkpoint and has_sam2_config
    if pred_sample is not None and (
        args.pred_video or args.generated_masks_dir or has_sam2
    ):
        raise ValueError(
            "--pred_sample_dir is a complete prediction input and cannot be combined "
            "with --pred_video, --generated_masks_dir, or SAM2 options"
        )
    if args.generated_masks_dir and has_sam2:
        raise ValueError(
            "Choose either --generated_masks_dir or SAM2 options for prediction masks"
        )
    pred_obj_ids_by_gt = (
        match_annotated_prediction_objects(sample.objects, pred_sample.objects)
        if pred_sample is not None
        else {obj_id: obj_id for obj_id in obj_ids}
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
        sample.num_frames, sample.fps, pred_frames.frame_count, pred_frames.fps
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
    if args.rollout_start_frame < 0 or args.rollout_start_frame >= evaluated_frames:
        raise ValueError(
            "--rollout_start_frame must select at least one evaluated frame: "
            f"got {args.rollout_start_frame}, valid range is [0, {evaluated_frames - 1}]"
        )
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
    if pred_sample is not None:
        pred_masks_raw = {
            obj_id: load_gt_masks(
                pred_sample, pred_obj_ids_by_gt[obj_id], pred_sample.num_frames, require_complete=True
            )
            for obj_id in obj_ids
        }
        pred_mask_fps = pred_sample.fps
    elif args.generated_masks_dir:
        generated_masks_dir = Path(args.generated_masks_dir).expanduser().resolve()
        require_complete_mask_sequence(
            generated_masks_dir,
            obj_ids,
            pred_frames.frame_count,
        )
        pred_masks_raw = {
            obj_id: load_masks(
                generated_masks_dir,
                obj_id,
                pred_frames.frame_count,
                pred_frames.height,
                pred_frames.width,
            )
            for obj_id in obj_ids
        }
        pred_mask_fps = pred_frames.fps
    else:
        if not has_sam2:
            raise ValueError(
                "Provide --generated_masks_dir, or both --sam2_checkpoint and --sam2_model_cfg"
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
        pred_mask_fps = pred_frames.fps

    pred_masks: Dict[int, List[Any]] = {}
    for obj_id in obj_ids:
        aligned = align_sequence_nearest(
            pred_masks_raw[obj_id], pred_mask_fps, sample.fps, evaluated_frames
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

    per_frame_rows: List[Dict[str, Any]] = []
    object_rows: List[Dict[str, Any]] = []
    for obj_id in obj_ids:
        rows, object_summary = compute_softbody_sequence_metrics(
            [mask & valid_region for mask in pred_masks[obj_id]],
            [mask & valid_region for mask in gt_masks[obj_id]],
            sample.fps,
            rollout_start_frame=args.rollout_start_frame,
            min_component_area_ratio=args.min_component_area_ratio,
            min_component_area_px=args.min_component_area_px,
            event_amplitude_threshold=args.event_amplitude_threshold,
            metric_mode=metric_mode,
            include_legacy_totals=getattr(args, "legacy_totals", True),
        )
        for row in rows:
            row["obj_id"] = obj_id
            row["pred_obj_id"] = pred_obj_ids_by_gt[obj_id]
            row["object_name"] = obj_names[obj_id]
        object_summary["obj_id"] = obj_id
        object_summary["pred_obj_id"] = pred_obj_ids_by_gt[obj_id]
        object_summary["object_name"] = obj_names[obj_id]
        per_frame_rows.extend(rows)
        object_rows.append(object_summary)

    aggregate_keys = (
        SOFTBODY_FULL_AGGREGATE_KEYS
        if metric_mode == "fullmetric"
        else SOFTBODY_MINIMAL_AGGREGATE_KEYS
    )
    summary: Dict[str, Any] = {
        "protocol": SOFTBODY_EVALUATION_PROTOCOL,
        "preprocessing_protocol": SPATIAL_PREPROCESSING_PROTOCOL,
        "metric_mode": metric_mode,
        "legacy_totals_enabled": bool(getattr(args, "legacy_totals", True)),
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
        "spatial_transform": spatial_metadata,
        "objects": object_rows,
    }
    if metric_mode == "fullmetric" and getattr(args, "legacy_totals", True):
        summary["softbody_total_score_protocol"] = SOFTBODY_TOTAL_SCORE_PROTOCOL
        aggregate_keys += SOFTBODY_LEGACY_SCORE_KEYS
    for key in aggregate_keys:
        summary[key] = nanmean([obj[key] for obj in object_rows if key in obj])

    if metric_mode == "fullmetric":
        if getattr(args, "legacy_totals", True):
            summary.update(aggregate_softbody_total_scores(object_rows))
        derived_event_rows = []
        for object_row in object_rows:
            for event in object_row["derived_event_metrics"]["events"]:
                derived_event_rows.append({**event, "obj_id": object_row["obj_id"]})
        duration_seconds = (evaluated_frames - 1) / sample.fps
        summary["derived_event_metrics"] = summarize_events(
            derived_event_rows, duration_seconds
        )

        gt_events = (
            _load_event_file(args.gt_events_json)
            if args.gt_events_json
            else list(sample.metadata.get("softbody_events", []))
        )
        if gt_events or args.pred_events_json:
            pred_events = (
                _load_event_file(args.pred_events_json)
                if args.pred_events_json
                else []
            )
            if pred_sample is not None and pred_events:
                pred_id_set = {object_id(obj) for obj in pred_sample.objects}
                gt_id_set = set(pred_obj_ids_by_gt.keys())
                gt_event_ids = {
                    int(ev["obj_id"]) if ev.get("obj_id") is not None else 1
                    for ev in gt_events
                }
                pred_event_ids = {
                    int(ev["obj_id"]) if ev.get("obj_id") is not None else 1
                    for ev in pred_events
                }
                gt_obj_ids_by_pred = {
                    pred_id: gt_id for gt_id, pred_id in pred_obj_ids_by_gt.items()
                }
                reserved_ids = gt_id_set | gt_event_ids | pred_id_set | pred_event_ids
                next_unmatched_id = min(reserved_ids, default=0) - 1
                unmatched_remap: Dict[int, int] = {}
                remapped_pred_events = []
                for event in pred_events:
                    raw_id = int(event["obj_id"]) if event.get("obj_id") is not None else 1
                    if raw_id in gt_obj_ids_by_pred:
                        event = {**event, "obj_id": gt_obj_ids_by_pred[raw_id]}
                    elif raw_id in pred_id_set and (raw_id in gt_id_set or raw_id in gt_event_ids):
                        if raw_id not in unmatched_remap:
                            unmatched_remap[raw_id] = next_unmatched_id
                            next_unmatched_id -= 1
                        event = {**event, "obj_id": unmatched_remap[raw_id]}
                    remapped_pred_events.append(event)
                pred_events = remapped_pred_events
            gt_duration_seconds = (sample.num_frames - 1) / sample.fps
            pred_duration_seconds = (pred_frames.frame_count - 1) / pred_frames.fps
            if pred_sample is not None:
                pred_duration_seconds = max(
                    pred_duration_seconds,
                    (pred_sample.num_frames - 1) / pred_sample.fps,
                )
            summary["annotated_event_metrics"] = match_annotated_events(
                gt_events,
                pred_events,
                duration_seconds,
                gt_duration_seconds=gt_duration_seconds,
                pred_duration_seconds=pred_duration_seconds,
            )

    summary["appearance_enabled"] = appearance_enabled
    if appearance_enabled:
        appearance_rows, appearance_summary = compute_video_appearance_metrics(
            aligned_frame_paths,
            gt_rgb_paths,
            sample.fps,
            rollout_start_frame=args.rollout_start_frame,
            valid_mask=valid_region,
            device=getattr(args, "appearance_device", "auto"),
            roi=getattr(args, "appearance_roi", None),
            compute_lpips=not getattr(args, "skip_lpips", False),
        )
        summary.update(appearance_summary)
        write_csv(
            output_dir / "per_frame_softbody_appearance.csv",
            appearance_rows,
            list(appearance_rows[0]),
        )

    per_frame_fields = sorted({key for row in per_frame_rows for key in row})
    write_csv(output_dir / "per_frame_softbody_metrics.csv", per_frame_rows, per_frame_fields)
    flattened_objects = []
    for row in object_rows:
        flattened_objects.append({
            key: value
            for key, value in row.items()
            if not isinstance(value, (dict, list))
        })
    object_fields = sorted({key for row in flattened_objects for key in row})
    write_csv(output_dir / "per_object_softbody_metrics.csv", flattened_objects, object_fields)
    save_json(output_dir / "sample_softbody_metrics.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate paired soft-body video rollouts.")
    parser.add_argument("--gt_sample_dir", required=True)
    parser.add_argument("--pred_video")
    parser.add_argument(
        "--pred_sample_dir",
        help="Annotated prediction sample; uses its masks and render.mp4 directly.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--metric_mode",
        choices=SOFTBODY_METRIC_MODES,
        default="fullmetric",
        help=(
            "fullmetric computes all soft-body metrics; minimal computes only "
            "Raw IoU, Boundary CD, and Boundary HD95."
        ),
    )
    parser.add_argument("--generated_masks_dir")
    parser.add_argument("--sam2_checkpoint")
    parser.add_argument("--sam2_model_cfg")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    parser.add_argument(
        "--rollout_start_frame",
        type=int,
        default=1,
        help="First frame included in rollout summaries; must be within the evaluated sequence.",
    )
    parser.add_argument("--min_component_area_ratio", type=float, default=0.001)
    parser.add_argument("--min_component_area_px", type=int, default=4)
    parser.add_argument("--event_amplitude_threshold", type=float, default=0.02)
    parser.add_argument("--gt_events_json")
    parser.add_argument("--pred_events_json")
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
