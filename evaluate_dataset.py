import argparse
from pathlib import Path

from evaluate_rigidbench import build_parser as build_sample_parser, evaluate
from io_utils import load_json, resolve_batch_output_dirs, save_json, write_csv
from metrics_depth import RIGIDBENCH_MAX_VALID_DEPTH
from metric_options import add_legacy_totals_argument
from spatial_align import add_spatial_transform_args


def _csv_scalar_summary(summary):
    """Keep batch CSV machine-readable; full nested data remains in JSON."""
    row = {key: value for key, value in summary.items()
           if value is None or isinstance(value, (str, int, float, bool))}
    return row


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate VidPhysOracle rigid-body metrics from a manifest."
    )
    parser.add_argument("--manifest", required=True, help="JSON list of {gt_sample_dir, pred_video, name}.")
    parser.add_argument("--output_dir", required=True, help="Batch output directory.")
    parser.add_argument(
        "--metrics", nargs="+", default=["mask"],
        choices=["mask", "ate", "depth", "perceptual"],
        help="Independent groups: 'ate' skips prediction masks/SAM2; 'mask ate' also computes the rigid total.",
    )
    parser.add_argument("--rollout_start_frame", type=int, default=1)
    parser.add_argument("--sam2_checkpoint")
    parser.add_argument("--sam2_model_cfg")
    parser.add_argument("--sam2_prompt", choices=["mask", "box"], default="mask")
    parser.add_argument("--mask_threshold", type=float, default=0.0)
    parser.add_argument(
        "--skip_lpips",
        action="store_true",
        help="Compute SSIM and the RGB temporal baseline, skipping LPIPS.",
    )
    parser.add_argument("--video_depth_anything_dir")
    parser.add_argument("--vda_checkpoint")
    parser.add_argument("--vda_encoder", choices=["vits", "vitb", "vitl"], default="vitl")
    parser.add_argument("--vda_metric", action="store_true")
    parser.add_argument("--vda_input_size", type=int, default=518)
    parser.add_argument("--vda_max_res", type=int, default=1280)
    parser.add_argument("--vda_fp32", action="store_true")
    parser.add_argument(
        "--depth_max_valid",
        type=float,
        default=RIGIDBENCH_MAX_VALID_DEPTH,
    )
    parser.add_argument("--cotracker_checkpoint")
    parser.add_argument(
        "--pred_depth_space",
        choices=["source_video", "gt_aligned"],
        default="source_video",
    )
    parser.add_argument("--pred_depth_fps", type=float)
    parser.add_argument(
        "--pred_tracks_space",
        choices=["source_video", "gt_aligned"],
        default="gt_aligned",
    )
    parser.add_argument("--pred_tracks_fps", type=float)
    add_spatial_transform_args(parser)
    add_legacy_totals_argument(parser)
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest))
    output_dir = Path(args.output_dir).expanduser().resolve()
    sample_destinations = resolve_batch_output_dirs(
        manifest,
        output_dir,
        reserved_names=("dataset_summary.csv", "dataset_summary.json"),
    )
    summaries = []

    sample_parser = build_sample_parser()
    for item, (name, sample_output_dir) in zip(manifest, sample_destinations):
        sample_args = sample_parser.parse_args([
            "--gt_sample_dir", item["gt_sample_dir"],
            "--pred_video", item["pred_video"],
            "--output_dir", str(sample_output_dir),
            "--metrics", *args.metrics,
            "--rollout_start_frame", str(args.rollout_start_frame),
            "--legacy_totals" if args.legacy_totals else "--no_legacy_totals",
            *(["--sam2_checkpoint", args.sam2_checkpoint] if args.sam2_checkpoint else []),
            *(["--sam2_model_cfg", args.sam2_model_cfg] if args.sam2_model_cfg else []),
            "--sam2_prompt", args.sam2_prompt,
            "--mask_threshold", str(args.mask_threshold),
            *(["--skip_lpips"] if args.skip_lpips else []),
            *(["--generated_masks_dir", item["generated_masks_dir"]] if "generated_masks_dir" in item else []),
            *(["--pred_depth_dir", item["pred_depth_dir"]] if "pred_depth_dir" in item else []),
            *(["--pred_tracks_dir", item["pred_tracks_dir"]] if "pred_tracks_dir" in item else []),
            *(["--video_depth_anything_dir", args.video_depth_anything_dir] if args.video_depth_anything_dir else []),
            *(["--vda_checkpoint", args.vda_checkpoint] if args.vda_checkpoint else []),
            "--vda_encoder", args.vda_encoder,
            *(["--vda_metric"] if args.vda_metric else []),
            "--vda_input_size", str(args.vda_input_size),
            "--vda_max_res", str(args.vda_max_res),
            *(["--vda_fp32"] if args.vda_fp32 else []),
            "--depth_max_valid", str(args.depth_max_valid),
            "--pred_depth_space", str(item.get("pred_depth_space", args.pred_depth_space)),
            *(
                ["--pred_depth_fps", str(item.get("pred_depth_fps", args.pred_depth_fps))]
                if item.get("pred_depth_fps", args.pred_depth_fps) is not None
                else []
            ),
            "--pred_tracks_space", str(item.get("pred_tracks_space", args.pred_tracks_space)),
            *(
                ["--pred_tracks_fps", str(item.get("pred_tracks_fps", args.pred_tracks_fps))]
                if item.get("pred_tracks_fps", args.pred_tracks_fps) is not None
                else []
            ),
            "--spatial_policy", str(item.get("spatial_policy", args.spatial_policy)),
            "--aspect_ratio_tolerance", str(item.get("aspect_ratio_tolerance", args.aspect_ratio_tolerance)),
            *(["--cotracker_checkpoint", args.cotracker_checkpoint] if args.cotracker_checkpoint else []),
        ])
        summary = evaluate(sample_args)
        summary["name"] = name
        summaries.append(summary)

    csv_summaries = [_csv_scalar_summary(row) for row in summaries]
    fields = sorted({key for row in csv_summaries for key in row})
    write_csv(output_dir / "dataset_summary.csv", csv_summaries, fields)
    save_json(output_dir / "dataset_summary.json", summaries)


if __name__ == "__main__":
    main()
