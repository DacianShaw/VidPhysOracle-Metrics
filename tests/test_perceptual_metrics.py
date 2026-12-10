"""Numeric oracles and end-to-end checks; never download model weights in tests."""
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_fluid import build_parser, evaluate
from io_utils import frame_name, write_rgb
from metrics_fluid import compute_fluid_sequence_metrics
from metrics_perceptual import (
    _lpips_model, _to_float_rgb, compute_video_appearance_metrics,
    lpips_backbone_path, lpips_rgb, rgb_increment_neg_mse,
    rgb_temporal_baseline, ssim_rgb,
)


@pytest.fixture(autouse=True)
def no_weight_downloads(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Tests must not download weights")
    monkeypatch.setattr(torch.hub, "download_url_to_file", reject)


@pytest.fixture
def pretrained_weights():
    if not lpips_backbone_path().is_file():
        pytest.skip("Pretrained AlexNet cache absent; integration test does not download")


@pytest.fixture
def rgb():
    return np.random.default_rng(42).integers(0, 256, (64, 96, 3), dtype=np.uint8)


def test_uint8_dark_pixels_and_float_inputs_have_same_scale():
    dark = np.ones((32, 32, 3), dtype=np.uint8)
    np.testing.assert_array_equal(_to_float_rgb(dark), dark.astype(np.float32) / 255)
    np.testing.assert_array_equal(_to_float_rgb(dark.astype(np.float32) / 255), _to_float_rgb(dark))


@pytest.mark.parametrize("bad", [
    np.zeros((32, 32)), np.zeros((32, 32, 4)), np.zeros((0, 32, 3)),
    np.full((32, 32, 3), np.nan), np.full((32, 32, 3), -0.1),
    np.full((32, 32, 3), 1.1), np.zeros((32, 32, 3), dtype=np.uint16),
])
def test_invalid_rgb_is_not_silently_clipped(bad):
    with pytest.raises(ValueError):
        _to_float_rgb(bad)


def _ssim_oracle(a, b):
    # Independent float64 implementation of the published local SSIM formula.
    a, b = a.astype(np.float64) / 255, b.astype(np.float64) / 255
    kernel = cv2.getGaussianKernel(11, 1.5)
    def smooth(x):
        return cv2.sepFilter2D(x, -1, kernel, kernel)[5:-5, 5:-5]
    ma, mb = smooth(a), smooth(b)
    va, vb = smooth(a * a) - ma * ma, smooth(b * b) - mb * mb
    cov = smooth(a * b) - ma * mb
    return np.mean(((2 * ma * mb + .01**2) * (2 * cov + .03**2)) /
                   ((ma * ma + mb * mb + .01**2) * (va + vb + .03**2)))


def test_ssim_matches_independent_formula_and_identity(rgb):
    changed = np.clip(rgb.astype(np.float32) * .65 + 12, 0, 255).astype(np.uint8)
    assert ssim_rgb(rgb, rgb) == pytest.approx(1, abs=1e-6)
    assert ssim_rgb(rgb, changed) == pytest.approx(_ssim_oracle(rgb, changed), abs=2e-6)
    assert ssim_rgb(rgb, changed) == pytest.approx(ssim_rgb(changed, rgb), abs=1e-6)


def test_small_images_are_rejected_instead_of_implicit_resizing():
    with pytest.raises(ValueError, match="11x11"):
        ssim_rgb(np.zeros((10, 50, 3)), np.zeros((10, 50, 3)))
    with pytest.raises(ValueError, match="32x32"):
        lpips_rgb(np.zeros((31, 50, 3)), np.zeros((31, 50, 3)))


def test_missing_backbone_fails_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    _lpips_model.cache_clear()
    with pytest.raises(FileNotFoundError, match="never downloads"):
        _lpips_model()


def test_lpips_matches_official_forward(rgb, pretrained_weights):
    import lpips

    other = cv2.GaussianBlur(rgb, (9, 9), 2)
    official = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
    a, b = [torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None] for x in (rgb, other)]
    with torch.no_grad():
        expected = official(a, b).item()
    assert lpips_rgb(rgb, other) == pytest.approx(expected, abs=2e-6)
    assert lpips_rgb(rgb, rgb) == pytest.approx(0, abs=1e-8)
    assert lpips_rgb(other, rgb) == pytest.approx(expected, abs=2e-6)
    assert expected > 0


def _write_sequence(root, images):
    paths = [root / frame_name(i) for i in range(len(images))]
    for path, image in zip(paths, images):
        write_rgb(path, image)
    return paths


def test_appearance_detects_errors_hidden_by_identical_masks(tmp_path, rgb, pretrained_weights):
    gt = _write_sequence(tmp_path / "gt", [rgb, rgb, rgb])
    dark = (rgb.astype(np.float32) * .4).astype(np.uint8)
    pred = _write_sequence(tmp_path / "pred", [dark, rgb, dark])
    mask = np.ones(rgb.shape[:2], dtype=bool)
    _, mask_summary = compute_fluid_sequence_metrics([mask] * 3, [mask] * 3, 24)
    assert mask_summary['raw_iou_rollout_mean'] == 1
    assert mask_summary['occupancy_fss_s02h_rollout_mean'] == 1
    rows, summary = compute_video_appearance_metrics(pred, gt, 24, device="cpu")
    assert summary['rgb_ssim_rollout_mean'] == pytest.approx(np.mean([rows[1]['rgb_ssim'], rows[2]['rgb_ssim']]))
    assert summary['rgb_lpips_rollout_mean'] == pytest.approx(np.mean([rows[1]['rgb_lpips'], rows[2]['rgb_lpips']]))
    assert summary['rgb_ssim_rollout_mean'] < 1
    assert summary['rgb_lpips_rollout_mean'] > 0
    assert rows[1]['rgb_ssim'] == pytest.approx(1)
    assert rows[1]['rgb_lpips'] == pytest.approx(0, abs=1e-8)
    assert summary['appearance']['evaluated_rollout_frames'] == 2
    assert summary['appearance']['aggregation'] == 'frame_mean_not_object_mean'
    assert len(summary['appearance']['weight_sha256']['alexnet']) == 64


def test_padding_excluded_and_fixed_roi_not_used_for_full_score(tmp_path, rgb, pretrained_weights):
    # A 64x96 valid image inside an 80x96 canvas, with intentionally wrong padding.
    canvas = np.pad(rgb, ((8, 8), (0, 0), (0, 0)))
    changed = canvas.copy()
    changed[:8] = 255
    changed[-8:] = 255
    gt = _write_sequence(tmp_path / "gt", [canvas])
    pred = _write_sequence(tmp_path / "pred", [changed])
    valid = np.zeros((80, 96), dtype=bool)
    valid[8:72] = True
    _, same = compute_video_appearance_metrics(pred, gt, 24, 0, valid_mask=valid, device="cpu")
    assert same['rgb_ssim_rollout_mean'] == pytest.approx(1)
    assert same['rgb_lpips_rollout_mean'] == pytest.approx(0, abs=1e-8)
    changed[8:72, 48:] = 0  # Error outside a fixed left-hand ROI remains in full scores.
    write_rgb(pred[0], changed)
    _, out = compute_video_appearance_metrics(pred, gt, 24, 0, valid_mask=valid, device="cpu", roi=[0, 0, 48, 72])
    assert out['rgb_roi_ssim_rollout_mean'] == pytest.approx(1)
    assert out['rgb_roi_lpips_rollout_mean'] == pytest.approx(0, abs=1e-8)
    assert out['rgb_ssim_rollout_mean'] < 1
    assert out['rgb_lpips_rollout_mean'] > 0
    assert out['appearance']['regions_xyxy']['rgb_roi'] == [0, 8, 48, 72]


@pytest.mark.parametrize('kwargs', [
    {'rollout_start_frame': -1}, {'rollout_start_frame': 1}, {'fps': 0}, {'fps': float('nan')},
    {'roi': [-1, 0, 64, 64]}, {'roi': [0, 0, 16, 16]}, {'roi': [0, 0, 97, 64]},
    {'roi': [0., 0, 64, 64]}, {'valid_mask': np.zeros((64, 96), dtype=bool)},
    {'valid_mask': np.eye(64, 96, dtype=bool)}, {'valid_mask': np.ones((32, 32), dtype=bool)},
])
def test_sequence_rejects_invalid_protocol_before_model_loading(tmp_path, rgb, kwargs):
    paths = _write_sequence(tmp_path, [rgb])
    options = {'fps': 24, 'rollout_start_frame': 0, 'device': 'cpu', **kwargs}
    with pytest.raises(ValueError):
        compute_video_appearance_metrics(paths, paths, **options)


def test_sequence_length_and_frame_shapes(tmp_path, rgb, pretrained_weights):
    paths = _write_sequence(tmp_path / 'gt', [rgb, rgb])
    with pytest.raises(ValueError, match='equal lengths'):
        compute_video_appearance_metrics(paths[:1], paths, 24)
    short = _write_sequence(tmp_path / 'pred', [rgb, rgb[:32]])
    with pytest.raises(ValueError, match='frame 1'):
        compute_video_appearance_metrics(short, paths, 24, device='cpu')


def test_gpu_cpu_parity(rgb, pretrained_weights):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    other = (rgb.astype(np.float32) * .5).astype(np.uint8)
    assert ssim_rgb(rgb, other, 'cuda:0') == pytest.approx(ssim_rgb(rgb, other), abs=1e-5)
    assert lpips_rgb(rgb, other, 'cuda:0') == pytest.approx(lpips_rgb(rgb, other), abs=2e-5)


@pytest.mark.parametrize('mode', ['minimal', 'fullmetric'])
def test_fluid_cli_appearance_is_opt_in_and_does_not_change_masks(tmp_path, rgb, pretrained_weights, mode):
    gt_dir = tmp_path / 'gt'
    gt_dir.mkdir()
    (gt_dir / 'metadata.json').write_text(json.dumps({
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 3,
        'objects': [{'obj_id': 1, 'name': 'liquid'}],
    }))
    video = tmp_path / 'prediction.avi'
    # Prediction samples twice as fast: GT frames map to prediction indices 0,2,4.
    # Wrong odd frames must not leak into appearance scoring.
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 24, (96, 64))
    assert writer.isOpened()
    masks = tmp_path / 'masks' / 'obj_0001'
    (gt_dir / 'masks' / 'obj_0001').mkdir(parents=True)
    masks.mkdir(parents=True)
    for i in range(5):
        frame = np.roll(rgb, i // 2, axis=1) if i % 2 == 0 else np.zeros_like(rgb)
        writer.write(frame[:, :, ::-1])
        if i % 2 == 0:
            write_rgb(gt_dir / 'rgb' / frame_name(i // 2), frame)
        mask = np.zeros((64, 96), dtype=np.uint8)
        mask[10:50, 20+i//2:60+i//2] = 255
        assert cv2.imwrite(str(masks / frame_name(i)), mask)
        if i % 2 == 0:
            assert cv2.imwrite(str(gt_dir / 'masks' / 'obj_0001' / frame_name(i // 2)), mask)
    writer.release()
    common = ['--gt_sample_dir', str(gt_dir), '--pred_video', str(video),
              '--generated_masks_dir', str(masks.parent), '--metric_mode', mode,
              '--fluid_kind', 'liquid', '--legacy_totals']
    summaries = []
    for enabled in (False, True):
        out = tmp_path / str(enabled)
        args = common + ['--output_dir', str(out)]
        if enabled:
            args += ['--appearance_metrics', '--appearance_device', 'cpu', '--appearance_roi', '16', '8', '80', '56']
        summaries.append(evaluate(build_parser().parse_args(args)))
        assert (out / 'per_frame_fluid_appearance.csv').exists() == enabled
    before, after = summaries
    for key in before:
        if key != 'appearance_enabled':
            # JSON comparison handles NaN-valued mask metrics consistently.
            assert json.dumps(before[key], sort_keys=True) == json.dumps(after[key], sort_keys=True)
    assert 'rgb_ssim_rollout_mean' not in before
    assert before['fluid_total_score'] == after['fluid_total_score'] == 100
    assert after['pred_fps'] == 24 and after['gt_fps'] == 12 and after['evaluated_frames'] == 3
    assert after['rgb_ssim_rollout_mean'] == pytest.approx(1, abs=1e-6)
    assert after['rgb_lpips_rollout_mean'] == pytest.approx(0, abs=1e-8)
    assert after['rgb_roi_ssim_rollout_mean'] == pytest.approx(1, abs=1e-6)
    assert 'rgb_ssim_rollout_mean' not in after['objects'][0]
    bad_args = common + ['--output_dir', str(tmp_path / 'bad'), '--appearance_roi', '0', '0', '40', '40']
    with pytest.raises(ValueError, match='requires --appearance_metrics'):
        evaluate(build_parser().parse_args(bad_args))
    with pytest.raises(ValueError, match='at least one evaluated frame'):
        evaluate(build_parser().parse_args(common + [
            '--output_dir', str(tmp_path / 'bad_rollout'), '--rollout_start_frame', '99']))
    (masks / frame_name(4)).unlink()
    with pytest.raises(FileNotFoundError):
        evaluate(build_parser().parse_args(common + ['--output_dir', str(tmp_path / 'missing')]))


def test_smoke_uses_fluid_path_with_empty_start_and_continuous_appearance(tmp_path, pretrained_weights):
    """Verify empty frame 0 and continuous appearance on a synthetic plume."""
    sample = tmp_path / 'smoke'
    sample.mkdir()
    (sample / 'metadata.json').write_text(json.dumps({
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 4,
        'objects': [{'obj_id': 1, 'name': 'smoke'}],
    }))
    yy, xx = np.mgrid[:64, :96]
    paths, masks = [], []
    video = tmp_path / 'faded.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (96, 64))
    assert writer.isOpened()
    mask_dir = sample / 'masks' / 'obj_0001'
    mask_dir.mkdir(parents=True)
    for i in range(4):
        plume = np.exp(-((xx - 48)**2 / 180 + (yy - (48 - 6*i))**2 / 90))
        plume *= i > 0
        gray = (20 + 210 * plume).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        path = sample / 'rgb' / frame_name(i)
        write_rgb(path, rgb)
        paths.append(path)
        mask = plume > .08
        masks.append(mask)
        assert cv2.imwrite(str(mask_dir / frame_name(i)), mask.astype(np.uint8) * 255)
        faded = (20 + (rgb.astype(np.float32) - 20) * .4).astype(np.uint8)
        writer.write(faded[..., ::-1])
    writer.release()
    args = build_parser().parse_args([
        '--gt_sample_dir', str(sample), '--pred_video', str(video),
        '--generated_masks_dir', str(mask_dir.parent), '--output_dir', str(tmp_path / 'out'),
        '--appearance_metrics', '--appearance_device', 'cpu', '--fluid_kind', 'smoke', '--legacy_totals',
    ])
    result = evaluate(args)
    assert result['objects'][0]['object_name'] == 'smoke'
    assert result['fluid_total_score'] is None
    assert result['fluid_total_score_reason'] == 'smoke_total_not_supported'
    assert result['raw_iou_rollout_mean'] == 1
    assert result['temporal_change_fss_s02h_rollout_mean'] == 1
    assert result['rgb_ssim_rollout_mean'] < .99
    assert result['rgb_lpips_rollout_mean'] > 0
    _, identity = compute_video_appearance_metrics(paths, paths, 12, device='cpu')
    assert identity['rgb_ssim_rollout_mean'] == pytest.approx(1)
    assert identity['rgb_lpips_rollout_mean'] == pytest.approx(0, abs=1e-8)
    _, frozen = compute_fluid_sequence_metrics([masks[0]] * 4, masks, 12)
    assert frozen['temporal_change_fss_s02h_rollout_mean'] == 0
    assert frozen['object_missing_rate'] == 1
    with pytest.raises(ValueError, match='cannot be combined with --pred_video'):
        args.pred_sample_dir = str(sample)
        args.generated_masks_dir = None
        evaluate(args)


def test_batch_forwards_appearance_options_and_exports_flat_scores(tmp_path, monkeypatch):
    import evaluate_fluid_dataset as batch

    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([
        {'name': 'enabled', 'gt_sample_dir': 'gt', 'pred_sample_dir': 'pred', 'appearance_roi': [0, 0, 48, 64]},
        {'name': 'disabled', 'gt_sample_dir': 'gt', 'pred_sample_dir': 'pred', 'appearance_metrics': False},
    ]))
    calls = []
    def fake_evaluate(args):
        calls.append(args)
        if args.appearance_metrics:
            return {'appearance_enabled': True, 'rgb_ssim_rollout_mean': .9, 'rgb_lpips_rollout_mean': .1,
                    'appearance': {'regions_xyxy': {}}}
        return {'appearance_enabled': False}
    monkeypatch.setattr(batch, 'evaluate', fake_evaluate)
    monkeypatch.setattr(sys, 'argv', ['evaluate_fluid_dataset.py', '--manifest', str(manifest),
        '--output_dir', str(tmp_path / 'out'), '--appearance_metrics', '--appearance_device', 'cpu',
        '--appearance_roi', '0', '0', '64', '64'])
    batch.main()
    assert calls[0].appearance_metrics and calls[0].appearance_device == 'cpu'
    assert calls[0].appearance_roi == [0, 0, 48, 64]
    assert not calls[1].appearance_metrics and calls[1].appearance_roi is None
    saved = json.loads((tmp_path / 'out' / 'dataset_fluid_summary.json').read_text())
    assert saved[0]['rgb_ssim_rollout_mean'] == .9
    assert 'appearance' not in saved[0]
    assert 'rgb_ssim_rollout_mean' not in saved[1]
    manifest.write_text(json.dumps([{'gt_sample_dir': 'gt', 'appearance_metrics': 'false'}]))
    with pytest.raises(ValueError, match='must be a boolean'):
        batch.main()


def test_rgb_temporal_baseline_signed_formula_and_padding_exclusion(tmp_path):
    # Exact signed increment check: GT jumps +51/255 (+0.2), Pred jumps -51/255 (-0.2) -> diff = -0.4 -> -MSE = -0.16.
    base = np.full((16, 16, 3), 102, dtype=np.uint8)
    gt_next = np.full((16, 16, 3), 153, dtype=np.uint8)
    pred_next = np.full((16, 16, 3), 51, dtype=np.uint8)
    assert rgb_increment_neg_mse(gt_next, base, gt_next, base) == 0.0
    assert rgb_increment_neg_mse(pred_next, base, gt_next, base) == pytest.approx(-0.16, abs=1e-12)

    # Padded rows must be excluded from both numerator and denominator.
    padded_base = np.pad(base, ((4, 4), (0, 0), (0, 0)))
    padded_gt = np.pad(gt_next, ((4, 4), (0, 0), (0, 0)))
    padded_pred = np.pad(pred_next, ((4, 4), (0, 0), (0, 0)))
    padded_pred[:4] = 255  # large error inside padding
    valid = np.zeros((24, 16), dtype=bool)
    valid[4:20] = True
    assert rgb_increment_neg_mse(padded_pred, padded_base, padded_gt, padded_base, valid_mask=valid) == pytest.approx(
        -0.16, abs=1e-12
    )
    assert np.isnan(rgb_increment_neg_mse(base, base, base, base, valid_mask=np.zeros((16, 16), dtype=bool)))

    # 1-frame sequence has 0 transitions and returns NaN (never 0.0).
    single = _write_sequence(tmp_path / 'single', [base])
    frame_scores, mean_score, count = rgb_temporal_baseline(single, single, start_frame=0)
    assert len(frame_scores) == 1 and np.isnan(frame_scores[0])
    assert np.isnan(mean_score) and count == 0


def test_appearance_skip_lpips_works_offline_and_down_to_11px(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_cache"))
    _lpips_model.cache_clear()
    rng = np.random.default_rng(7)
    a = rng.integers(0, 200, (16, 16, 3), dtype=np.uint8)
    b = np.clip(a.astype(np.int32) + 20, 0, 255).astype(np.uint8)
    c = np.clip(a.astype(np.int32) + 40, 0, 255).astype(np.uint8)
    gt = _write_sequence(tmp_path / "gt", [a, b, c])
    pred = _write_sequence(tmp_path / "pred", [a, a, b])
    rows, summary = compute_video_appearance_metrics(
        pred, gt, 24.0, rollout_start_frame=1, device="cpu", compute_lpips=False,
    )
    assert "rgb_lpips" not in rows[0]
    assert "rgb_lpips_rollout_mean" not in summary
    assert summary["appearance"]["lpips_enabled"] is False
    assert summary["appearance"]["weight_sha256"] == {}
    assert summary["rgb_ssim_rollout_mean"] < 1.0
    assert summary["rgb_temporal_baseline_transitions"] == 2
    assert summary["rgb_temporal_baseline_rollout_mean"] < 0.0
    assert np.isnan(rows[0]["rgb_temporal_baseline"])
    assert np.isfinite(rows[1]["rgb_temporal_baseline"])


def test_rigid_perceptual_skip_lpips_needs_no_gt_masks_and_reports_temporal_baseline(tmp_path, monkeypatch):
    import evaluate_rigidbench as rigid

    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_cache"))
    _lpips_model.cache_clear()
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    (gt_dir / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 3, "objects": [],
    }))
    rng = np.random.default_rng(11)
    frames = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(3)]
    video = tmp_path / "pred.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 12, (32, 32))
    assert writer.isOpened()
    for idx, frame in enumerate(frames):
        write_rgb(gt_dir / "rgb" / frame_name(idx), frame)
        writer.write(frame[:, :, ::-1])
    writer.release()

    summary = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt_dir), "--pred_video", str(video),
        "--output_dir", str(tmp_path / "out"), "--metrics", "perceptual", "--skip_lpips",
    ]))
    assert summary["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(summary["lpips"])
    assert summary["rgb_temporal_baseline"] == 0.0
    assert summary["rgb_temporal_baseline_transitions"] == 2


def test_softbody_appearance_metrics_skip_lpips_and_batch_forwarding(tmp_path, monkeypatch):
    import evaluate_softbody as soft
    import evaluate_softbody_dataset as soft_batch

    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_cache"))
    _lpips_model.cache_clear()
    gt_dir = tmp_path / "gt"
    (gt_dir / "masks" / "obj_0001").mkdir(parents=True)
    (gt_dir / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 3,
        "objects": [{"obj_id": 1, "name": "pad"}],
        "render_video": "render.avi",
    }))
    rng = np.random.default_rng(13)
    writer = cv2.VideoWriter(str(gt_dir / "render.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 12, (32, 32))
    assert writer.isOpened()
    for idx in range(3):
        frame = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        write_rgb(gt_dir / "rgb" / frame_name(idx), frame)
        writer.write(frame[:, :, ::-1])
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255
        assert cv2.imwrite(str(gt_dir / "masks" / "obj_0001" / frame_name(idx)), mask)
    writer.release()

    out = tmp_path / "soft_out"
    summary = soft.evaluate(soft.build_parser().parse_args([
        "--gt_sample_dir", str(gt_dir), "--pred_sample_dir", str(gt_dir),
        "--output_dir", str(out), "--appearance_metrics", "--skip_lpips", "--appearance_device", "cpu",
    ]))
    assert summary["appearance_enabled"] is True
    assert summary["rgb_ssim_rollout_mean"] == pytest.approx(1.0, abs=1e-6)
    assert summary["rgb_temporal_baseline_rollout_mean"] == 0.0
    assert summary["rgb_temporal_baseline_transitions"] == 2
    assert (out / "per_frame_softbody_appearance.csv").is_file()

    manifest = tmp_path / "soft_manifest.json"
    manifest.write_text(json.dumps([
        {"name": "case", "gt_sample_dir": str(gt_dir), "pred_sample_dir": str(gt_dir)},
    ]))
    batch_out = tmp_path / "soft_batch"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_softbody_dataset.py", "--manifest", str(manifest),
        "--output_dir", str(batch_out), "--appearance_metrics", "--skip_lpips", "--appearance_device", "cpu",
    ])
    soft_batch.main()
    batch_summary = json.loads((batch_out / "dataset_softbody_summary.json").read_text())
    assert batch_summary[0]["rgb_ssim_rollout_mean"] == pytest.approx(1.0, abs=1e-6)
    assert batch_summary[0]["rgb_temporal_baseline_rollout_mean"] == 0.0


def test_rigid_perceptual_one_frame_and_unrounded_linear_temporal_baseline(tmp_path):
    import evaluate_rigidbench as rigid

    # One-frame sequence with --rollout_start_frame 0 preserves SSIM and emits null temporal baseline.
    gt1 = tmp_path / "gt1"
    (gt1 / "rgb").mkdir(parents=True)
    (gt1 / "metadata.json").write_text(json.dumps({
        "fps": 12, "width": 32, "height": 32, "num_frames": 1, "objects": [],
    }))
    frame0 = np.full((32, 32, 3), 120, dtype=np.uint8)
    write_rgb(gt1 / "rgb" / frame_name(0), frame0)
    vid1 = tmp_path / "pred1.avi"
    writer = cv2.VideoWriter(str(vid1), cv2.VideoWriter_fourcc(*"FFV1"), 12, (32, 32))
    assert writer.isOpened()
    writer.write(frame0[:, :, ::-1])
    writer.release()

    out1 = tmp_path / "out1"
    s1 = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt1), "--pred_video", str(vid1),
        "--output_dir", str(out1), "--metrics", "perceptual",
        "--skip_lpips", "--rollout_start_frame", "0",
    ]))
    assert s1["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert math.isnan(s1["rgb_temporal_baseline"])
    assert s1["rgb_temporal_baseline_transitions"] == 0
    saved1 = json.loads((out1 / "sample_metrics.json").read_text())
    assert saved1["rgb_temporal_baseline"] is None

    # Unequal-FPS linear interpolation preserves unrounded float64 increments (0 -> 0.5 -> 1).
    gt2 = tmp_path / "gt2"
    (gt2 / "rgb").mkdir(parents=True)
    (gt2 / "metadata.json").write_text(json.dumps({
        "fps": 2, "width": 16, "height": 16, "num_frames": 3, "objects": [],
    }))
    zeros = np.zeros((16, 16, 3), dtype=np.uint8)
    ones = np.ones((16, 16, 3), dtype=np.uint8)
    for idx in range(3):
        write_rgb(gt2 / "rgb" / frame_name(idx), zeros)
    vid2 = tmp_path / "pred2.avi"
    writer = cv2.VideoWriter(str(vid2), cv2.VideoWriter_fourcc(*"FFV1"), 1, (16, 16))
    assert writer.isOpened()
    writer.write(zeros)
    writer.write(ones)
    writer.release()

    s2 = rigid.evaluate(rigid.build_parser().parse_args([
        "--gt_sample_dir", str(gt2), "--pred_video", str(vid2),
        "--output_dir", str(tmp_path / "out2"), "--metrics", "perceptual", "--skip_lpips",
    ]))
    expected = -((0.5 / 255.0) ** 2)
    assert s2["rgb_temporal_baseline"] == pytest.approx(expected, rel=1e-6)
    assert s2["rgb_temporal_baseline_transitions"] == 2
