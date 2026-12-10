"""Batch runner for the standalone soft-body evaluator."""

import argparse
from pathlib import Path

from evaluate_softbody import build_parser as build_sample_parser, evaluate
from io_utils import load_json, resolve_batch_output_dirs, save_json, write_csv
from metrics_perceptual import add_appearance_args
from metrics_softbody import SOFTBODY_METRIC_MODES
from metric_options import add_legacy_totals_argument
from spatial_align import add_spatial_transform_args


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch evaluate soft-body samples from a JSON manifest."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--metric_mode",
        choices=SOFTBODY_METRIC_MODES,
        default="fullmetric",
    )
    parser.add_argument("--rollout_start_frame", type=int, default=1)
    parser.add_argument("--min_component_area_ratio", type=float, default=0.001)
    parser.add_argument("--min_component_area_px", type=int, default=4)
    parser.add_argument("--event_amplitude_threshold", type=float, default=0.02)
    parser.add_argument("--sam2_checkpoint")
    parser.add_argument("--sam2_model_cfg")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    add_spatial_transform_args(parser)
    add_legacy_totals_argument(parser)
    add_appearance_args(parser)
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest))
    output_dir = Path(args.output_dir).expanduser().resolve()
    sample_destinations = resolve_batch_output_dirs(
        manifest,
        output_dir,
        reserved_names=("dataset_softbody_summary.csv", "dataset_softbody_summary.json"),
    )
    sample_parser = build_sample_parser()
    summaries = []
    for item, (name, sample_output_dir) in zip(manifest, sample_destinations):
        sample_args = [
            "--gt_sample_dir", item["gt_sample_dir"],
            "--output_dir", str(sample_output_dir),
            "--metric_mode", args.metric_mode,
            "--rollout_start_frame", str(args.rollout_start_frame),
            "--legacy_totals" if args.legacy_totals else "--no_legacy_totals",
            "--min_component_area_ratio", str(args.min_component_area_ratio),
            "--min_component_area_px", str(args.min_component_area_px),
            "--event_amplitude_threshold", str(args.event_amplitude_threshold),
            "--sam2_prompt", args.sam2_prompt,
            "--mask_threshold", str(args.mask_threshold),
            "--spatial_policy", str(item.get("spatial_policy", args.spatial_policy)),
            "--aspect_ratio_tolerance",
            str(item.get("aspect_ratio_tolerance", args.aspect_ratio_tolerance)),
        ]
        if item.get("pred_video"):
            sample_args.extend(["--pred_video", str(item["pred_video"])])
        if item.get("pred_sample_dir"):
            sample_args.extend(["--pred_sample_dir", str(item["pred_sample_dir"])])
        appearance_enabled = item.get("appearance_metrics", args.appearance_metrics)
        if not isinstance(appearance_enabled, bool):
            raise ValueError("Manifest appearance_metrics must be a boolean")
        if appearance_enabled:
            sample_args.append("--appearance_metrics")
        skip_lpips = item.get("skip_lpips", args.skip_lpips)
        if not isinstance(skip_lpips, bool):
            raise ValueError("Manifest skip_lpips must be a boolean")
        if skip_lpips:
            sample_args.append("--skip_lpips")
        sample_args.extend(["--appearance_device", str(item.get("appearance_device", args.appearance_device))])
        roi = item.get("appearance_roi", args.appearance_roi if appearance_enabled else None)
        if roi is not None:
            sample_args.extend(["--appearance_roi", *map(str, roi)])
        for option, value in [
            ("--generated_masks_dir", item.get("generated_masks_dir")),
            ("--gt_events_json", item.get("gt_events_json")),
            ("--pred_events_json", item.get("pred_events_json")),
        ]:
            if value:
                sample_args.extend([option, str(value)])
        if not item.get("pred_sample_dir") and not item.get("generated_masks_dir"):
            for option, value in [
                ("--sam2_checkpoint", args.sam2_checkpoint),
                ("--sam2_model_cfg", args.sam2_model_cfg),
            ]:
                if value:
                    sample_args.extend([option, str(value)])
        summary = evaluate(sample_parser.parse_args(sample_args))
        flat_summary = {
            key: value for key, value in summary.items() if not isinstance(value, (dict, list))
        }
        flat_summary["name"] = name
        summaries.append(flat_summary)

    fields = sorted({key for summary in summaries for key in summary})
    write_csv(output_dir / "dataset_softbody_summary.csv", summaries, fields)
    save_json(output_dir / "dataset_softbody_summary.json", summaries)


if __name__ == "__main__":
    main()
