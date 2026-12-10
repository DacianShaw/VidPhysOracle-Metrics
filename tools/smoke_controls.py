"""Run controlled perturbations on a renderer smoke opacity sequence."""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from io_utils import (  # noqa: E402
    ensure_dir, file_sha256, load_gt_occluders, load_gt_opacity, load_gt_sample, save_json, write_csv,
)
from metrics_smoke import (  # noqa: E402
    SMOKE_METRIC_PROTOCOL,
    SMOKE_OBSERVER_THRESHOLD,
    SMOKE_OPACITY_FLOOR,
    SMOKE_PRINCIPAL_THRESHOLD,
    SMOKE_SPREAD_ONSET_RATIO,
    SMOKE_SUPPORT_THRESHOLDS,
    compute_smoke_sequence_metrics,
    threshold_suffix,
)


CONTROL_SPECS: Dict[str, str] = {
    "identity": "unchanged field",
    "freeze_start": "field frozen at frame 0",
    "freeze_mid": "field frozen from the middle frame onward",
    "delay3": "field delayed by three frames, frame 0 repeated",
    "shift_005h": "field translated right by round(0.05H) pixels",
    "blur_001h": "Gaussian blur with sigma 0.01H",
    "blur_002h": "Gaussian blur with sigma 0.02H",
    "fade_050": "opacity multiplied by 0.5",
    "stretch_x2": "evolution slowed two times: frame t shows frame t//2",
    "dilate_001h": "observer nuisance: binary support dilated by round(0.01H) pixels",
    "observer_t005": "observer nuisance: support threshold 0.05",
    "observer_t015": "observer nuisance: support threshold 0.15",
}
NUISANCE_CONTROLS = ("dilate_001h", "observer_t005", "observer_t015")


def perturb_field(name: str, alpha: np.ndarray) -> np.ndarray:
    """Return the perturbed opacity sequence (T, H, W) for a field-level control."""
    if alpha.ndim != 3 or not alpha.size:
        raise ValueError("alpha must be a nonempty (T, H, W) array")
    count, height, _ = alpha.shape
    if name in ("identity", "dilate_001h", "observer_t005", "observer_t015"):
        return alpha
    if name == "freeze_start":
        return np.repeat(alpha[:1], count, axis=0)
    if name == "freeze_mid":
        mid = count // 2
        return np.stack([alpha[min(t, mid)] for t in range(count)])
    if name == "delay3":
        return np.stack([alpha[max(t - 3, 0)] for t in range(count)])
    if name == "shift_005h":
        shift = max(1, int(round(0.05 * height)))
        out = np.zeros_like(alpha)
        out[:, :, shift:] = alpha[:, :, :-shift]
        return out
    if name in ("blur_001h", "blur_002h"):
        sigma = (0.01 if name == "blur_001h" else 0.02) * height
        return np.stack([
            np.clip(cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT), 0.0, 1.0)
            for frame in alpha
        ])
    if name == "fade_050":
        return alpha * np.float32(0.5)
    if name == "stretch_x2":
        return np.stack([alpha[t // 2] for t in range(count)])
    raise ValueError(f"Unknown control: {name}")


def _effective_observer_threshold(name: str, threshold: float) -> float:
    if name == "observer_t005":
        return 0.05
    if name == "observer_t015":
        return 0.15
    return float(threshold)


def _binarize_control_support(name: str, field: np.ndarray, effective_threshold: float) -> np.ndarray:
    support = field > effective_threshold
    if name == "dilate_001h":
        radius = max(1, int(round(0.01 * field.shape[1])))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return np.stack([cv2.dilate(frame.astype(np.uint8), kernel).astype(bool) for frame in support])
    return support


def emulate_observer(name: str, field: np.ndarray, threshold: float) -> np.ndarray:
    """Binary visible support the observer would report for a field-level control."""
    effective_threshold = _effective_observer_threshold(name, threshold)
    return _binarize_control_support(name, field, effective_threshold)


def build_control(name: str, alpha: np.ndarray, threshold: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    if name not in CONTROL_SPECS:
        raise ValueError(f"Unknown control: {name}")
    effective_threshold = _effective_observer_threshold(name, threshold)
    field = perturb_field(name, alpha)
    support = _binarize_control_support(name, field, effective_threshold)
    return support, {
        "control": name,
        "description": CONTROL_SPECS[name],
        "observer_threshold": effective_threshold,
        "is_nuisance": name in NUISANCE_CONTROLS,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled deviations on a renderer smoke opacity field."
    )
    parser.add_argument("--gt_sample_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--controls", nargs="+", default=list(CONTROL_SPECS), choices=list(CONTROL_SPECS))
    parser.add_argument("--observer_threshold", type=float, default=SMOKE_OBSERVER_THRESHOLD)
    parser.add_argument("--support_thresholds", type=float, nargs="+", default=list(SMOKE_SUPPORT_THRESHOLDS))
    parser.add_argument("--principal_threshold", type=float, default=SMOKE_PRINCIPAL_THRESHOLD)
    parser.add_argument("--opacity_floor", type=float, default=SMOKE_OPACITY_FLOOR)
    parser.add_argument("--spread_onset_ratio", type=float, default=SMOKE_SPREAD_ONSET_RATIO)
    parser.add_argument("--rollout_start_frame", type=int, default=1)
    parser.add_argument("--occluder_threshold", type=float, default=0.5)
    parser.add_argument("--ignore_occluders", action="store_true")
    parser.add_argument("--smoke_total", action="store_true", help="Also report the 0-100 smoke Unified Physical Consistency Score (smoke_support_total_v2).")
    parser.add_argument("--downsample", type=int, default=1, help="Integer area-downsampling factor for speed.")
    return parser


REPORT_KEYS = (
    "raw_iou_rollout_mean", "boundary_iou_d010h_rollout_mean",
    "occupancy_fss_s02h_rollout_mean", "occupancy_fss_s10h_rollout_mean",
    "temporal_change_fss_s02h_rollout_mean", "temporal_change_fss_s10h_rollout_mean",
    "centroid_trajectory_error_h_mean", "projected_area_curve_mae",
    "spread_rms_h_curve_mae", "top_h_curve_mae",
    "spread_onset_time_error_seconds", "spread_onset_missing",
)


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    ensure_dir(output_dir)
    sample = load_gt_sample(Path(args.gt_sample_dir))
    fields = load_gt_opacity(sample, floor=args.opacity_floor)
    occluder_dirs = [] if args.ignore_occluders else [str(d) for d in sample.metadata.get("smoke_occluder_opacity_dirs", [])]
    occluded = (
        load_gt_occluders(sample, threshold=args.occluder_threshold) if occluder_dirs
        else [np.zeros_like(field, dtype=bool) for field in fields]
    )
    if args.downsample < 1:
        raise ValueError("--downsample must be a positive integer")
    if args.downsample > 1:
        size = (sample.width // args.downsample, sample.height // args.downsample)
        if min(size) < 1:
            raise ValueError("--downsample must leave at least one pixel per dimension")
        fields = [cv2.resize(field, size, interpolation=cv2.INTER_AREA) for field in fields]
        occluded = [
            cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            for mask in occluded
        ]
    alpha = np.stack(fields).astype(np.float32)
    observable = ~np.stack(occluded)
    # Perturb the opacity first, then apply the same target-frame exclusion on
    # both sides. Transforming an already-masked field would move occlusion holes
    # with the smoke and could introduce predictions inside excluded actors.
    opacity_dir = sample.sample_dir / str(sample.metadata["smoke_opacity_dir"])
    manifest = {
        "control_protocol": "smoke_opacity_controls_v2",
        "metric_protocol": SMOKE_METRIC_PROTOCOL,
        "gt_sample_dir": str(sample.sample_dir),
        "opacity_dir": str(opacity_dir),
        "opacity_sha256": {p.name: file_sha256(p) for p in sorted(opacity_dir.glob("*.png"))},
        "fps": sample.fps, "num_frames": len(fields),
        "evaluated_shape": list(alpha.shape[1:]), "downsample": args.downsample,
        "observer_threshold": args.observer_threshold, "support_thresholds": args.support_thresholds,
        "principal_threshold": args.principal_threshold,
        "opacity_floor": args.opacity_floor, "spread_onset_ratio": args.spread_onset_ratio,
        "rollout_start_frame": args.rollout_start_frame, "controls": args.controls,
        "smoke_total_enabled": args.smoke_total,
        "occluder_opacity_dirs": occluder_dirs, "occluder_threshold": args.occluder_threshold,
    }
    save_json(output_dir / "manifest.json", manifest)

    summaries: List[Dict[str, Any]] = []
    for name in args.controls:
        support, info = build_control(name, alpha, args.observer_threshold)
        rows, summary = compute_smoke_sequence_metrics(
            list(support), list(alpha), sample.fps,
            rollout_start_frame=args.rollout_start_frame,
            support_thresholds=args.support_thresholds,
            principal_threshold=args.principal_threshold,
            onset_ratio=args.spread_onset_ratio,
            include_total_score=args.smoke_total,
            valid_masks=list(observable),
        )
        summary = {**info, **summary}
        summaries.append(summary)
        write_csv(output_dir / f"per_frame_{name}.csv", rows, sorted({key for row in rows for key in row}))
        print(f"{name:14s} iou_{threshold_suffix(args.principal_threshold)}={summary['raw_iou_rollout_mean']:.4f}")
    save_json(output_dir / "controls_summary.json", summaries)
    flat = [{k: v for k, v in s.items() if not isinstance(v, (dict, list))} for s in summaries]
    write_csv(output_dir / "controls_summary.csv", flat, sorted({key for row in flat for key in row}))

    principal = threshold_suffix(args.principal_threshold)
    report_keys = list(REPORT_KEYS)
    if args.smoke_total:
        report_keys += ["smoke_total_score", "smoke_spatial_score", "smoke_temporal_score"]
    lines = ["| control | " + " | ".join(report_keys) + " | iou_" + threshold_suffix(args.support_thresholds[-1]) + " |",
             "| --- |" + " ---: |" * (len(report_keys) + 1)]
    for s in summaries:
        cells = []
        for key in report_keys:
            value = s.get(key) if key.startswith("smoke_") else s.get(f"{key}_{principal}")
            cells.append("" if value is None else (str(value) if isinstance(value, bool) else f"{value:.4f}"))
        last = s.get(f"raw_iou_rollout_mean_{threshold_suffix(args.support_thresholds[-1])}")
        cells.append("" if last is None else f"{last:.4f}")
        lines.append(f"| {s['control']} | " + " | ".join(cells) + " |")
    (output_dir / "response_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written to: {output_dir}")


if __name__ == "__main__":
    main()
