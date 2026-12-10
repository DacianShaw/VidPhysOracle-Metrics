"""Generate identity masks and depth/pose-projected tracks from a GT sample for ATE testing."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import (
    ensure_dir,
    frame_name,
    load_gt_depth,
    load_gt_masks,
    load_gt_sample,
    object_id,
    object_mask_dir,
    write_mask,
)
from metrics_point import (
    gt_point_trajectory_with_depth,
    gt_track_visibility,
    sample_mask_points,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Create ideal generated masks and pred_tracks from a GT sample for ATE smoke testing."
    )
    parser.add_argument("--gt_sample_dir", required=True, help="Annotated GT sample directory.")
    parser.add_argument("--output_dir", required=True, help="Directory to write ideal inputs.")
    parser.add_argument("--ate_points", type=int, default=20, help="Number of surface points per object.")
    return parser


def main():
    args = build_parser().parse_args()
    sample = load_gt_sample(Path(args.gt_sample_dir))
    if "object_poses" not in sample.metadata:
        raise RuntimeError(
            "Missing object_poses. For renderer-exported samples, provide object_global_frames/*.json "
            "so the loader can build per-frame object_poses."
        )

    output_dir = Path(args.output_dir)
    masks_out = output_dir / "generated_masks"
    tracks_out = output_dir / "pred_tracks"
    ensure_dir(masks_out)
    ensure_dir(tracks_out)
    stale_provenance = tracks_out / "provenance.json"
    if stale_provenance.exists():
        stale_provenance.unlink()

    frame_count = sample.num_frames
    gt_depths = load_gt_depth(sample, frame_count)

    for obj in sample.objects:
        obj_id = object_id(obj)
        gt_masks = load_gt_masks(sample, obj_id, frame_count, require_complete=True)

        obj_dir = object_mask_dir(masks_out, obj_id)
        ensure_dir(obj_dir)
        for frame_idx, mask in enumerate(gt_masks):
            write_mask(obj_dir / frame_name(frame_idx), mask)

        query_points = sample_mask_points(gt_masks[0], k=args.ate_points)
        if len(query_points) == 0:
            tracks = np.empty((0, frame_count, 2), dtype=np.float32)
            visibility = np.empty((0, frame_count), dtype=bool)
        else:
            tracks, camera_depths = gt_point_trajectory_with_depth(
                query_points,
                gt_depths[0],
                sample.metadata,
                obj_id,
                frame_count,
            )
            visibility = gt_track_visibility(
                tracks,
                camera_depths,
                gt_masks,
                gt_depths,
            )
        np.save(tracks_out / f"obj_{obj_id:04d}.npy", tracks.astype(np.float32))
        np.save(
            tracks_out / f"obj_{obj_id:04d}_visibility.npy",
            visibility.astype(bool),
        )

    print(f"frames={frame_count}")
    print(f"objects={len(sample.objects)}")
    print(f"wrote masks: {masks_out}")
    print(f"wrote tracks: {tracks_out}")


if __name__ == "__main__":
    main()
