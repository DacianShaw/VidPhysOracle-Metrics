"""Liquid-only aggregate: analytic invariants and actual evaluator integration."""
import copy
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_fluid import build_parser, evaluate
from io_utils import save_json
from metrics_fluid import (
    FLUID_TOTAL_SCORE_PROTOCOL, aggregate_fluid_total_scores,
    compute_fluid_sequence_metrics, compute_fluid_total_score,
)


def _skills(iou=1., boundary=1., occupancy=1., temporal=1.):
    return {
        'raw_iou_rollout_mean': iou,
        **{f'boundary_iou_{scale}_rollout_mean': boundary for scale in ('d005h', 'd010h')},
        **{f'occupancy_fss_{scale}_rollout_mean': occupancy for scale in ('s02h', 's10h')},
        **{f'temporal_change_fss_{scale}_rollout_mean': temporal for scale in ('s02h', 's10h')},
    }


def _total(summary, **kwargs):
    return compute_fluid_total_score(summary, **{
        'fluid_kind': 'liquid', 'gt_visible_frame_count': 3,
        'gt_change_transition_count': 2, **kwargs,
    })


def test_total_analytic_formula_and_native_scales():
    raw = _skills(iou=.3, boundary=.6, occupancy=.9, temporal=.25)
    before = copy.deepcopy(raw)
    result = _total(raw)
    assert result['fluid_spatial_score'] == pytest.approx(.6)
    assert result['fluid_temporal_score'] == pytest.approx(.25)
    assert result['fluid_total_score'] == pytest.approx(100 * np.sqrt(.15))
    assert result['fluid_total_score_valid']
    assert raw == before
    assert _total(_skills())['fluid_total_score'] == 100
    assert _total(_skills(temporal=0))['fluid_total_score'] == 0
    assert _total(_skills(iou=0, boundary=0, occupancy=0))['fluid_total_score'] == 0


def test_total_groups_scales_before_categories_and_excludes_diagnostics():
    raw = _skills(iou=.7, boundary=.4, occupancy=.8, temporal=.5)
    raw['boundary_iou_d010h_rollout_mean'] = .6
    raw['temporal_change_fss_s10h_rollout_mean'] = .9
    expected = 100 * np.sqrt(((.7 + .5 + .8) / 3) * .7)
    assert _total(raw)['fluid_total_score'] == pytest.approx(expected)
    raw.update({'boundary_hd95_h_rollout_mean': 999, 'centroid_trajectory_error_h_mean': 999,
                'projected_area_curve_mae': 999, 'object_missing_rate': 1,
                'rgb_ssim_rollout_mean': -1, 'rgb_lpips_rollout_mean': 999})
    assert _total(raw)['fluid_total_score'] == pytest.approx(expected)


@pytest.mark.parametrize('value', [None, float('nan'), float('inf'), -.1, 1.01])
@pytest.mark.parametrize('key', list(_skills()))
def test_required_metric_missing_or_invalid_does_not_redistribute_weights(key, value):
    raw = _skills()
    raw[key] = value
    result = _total(raw)
    assert not result['fluid_total_score_valid']
    assert result['fluid_total_score'] is None
    assert result['fluid_total_score_reason'] == 'invalid_required_metric'
    del raw[key]
    assert not _total(raw)['fluid_total_score_valid']


@pytest.mark.parametrize('kwargs,reason', [
    ({'fluid_kind': 'smoke'}, 'smoke_total_not_supported'),
    ({'fluid_kind': 'unspecified'}, 'liquid_type_not_declared'),
    ({'gt_visible_frame_count': 0}, 'no_visible_gt_rollout'),
    ({'gt_change_transition_count': 0}, 'no_gt_support_change'),
    ({'full_reference_coverage': False}, 'incomplete_gt_rollout'),
])
def test_nonapplicable_is_null_not_zero_or_perfect(kwargs, reason):
    result = _total(_skills(), **kwargs)
    assert result['fluid_total_score'] is None
    assert not result['fluid_total_score_valid']
    assert result['fluid_total_score_reason'] == reason
    # Strict JSON serializability without converting invalid totals to numeric 0.
    json.dumps(result, allow_nan=False)


def test_total_is_bounded_monotone_and_object_macro_not_category_macro():
    rng = np.random.default_rng(9)
    for _ in range(30):
        a = dict(zip(_skills(), rng.random(7)))
        b = {key: value + (1 - value) * .2 for key, value in a.items()}
        assert 0 <= _total(a)['fluid_total_score'] <= _total(b)['fluid_total_score'] <= 100
    a, b = _total(_skills(temporal=.01)), _total(_skills(iou=.01, boundary=.01, occupancy=.01))
    merged = aggregate_fluid_total_scores([a, b])
    assert merged['fluid_total_score'] == pytest.approx(10)
    assert merged['fluid_spatial_score'] == pytest.approx(.505)
    assert merged['fluid_temporal_score'] == pytest.approx(.505)
    assert merged['fluid_total_score_valid_object_count'] == 2
    invalid = aggregate_fluid_total_scores([a, _total(_skills(), gt_change_transition_count=0)])
    assert invalid['fluid_total_score'] is None
    assert invalid['fluid_total_score_valid_object_count'] == 1
    assert not aggregate_fluid_total_scores([])['fluid_total_score_valid']


@pytest.fixture
def liquid_case(tmp_path):
    root = tmp_path / 'gt'
    masks = root / 'masks' / 'obj_0001'
    masks.mkdir(parents=True)
    save_json(root / 'metadata.json', {
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 4,
        'objects': [{'obj_id': 1, 'name': 'liquid'}],
    })
    writer = cv2.VideoWriter(str(root / 'render.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 12, (96, 64))
    assert writer.isOpened()
    sequence = []
    for t in range(4):
        mask = np.zeros((64, 96), dtype=np.uint8)
        mask[20:50, 20+t*3:60+t*3] = 255
        assert cv2.imwrite(str(masks / f'{t:06d}.png'), mask)
        writer.write(np.repeat(mask[..., None], 3, axis=2))
        sequence.append(mask.astype(bool))
    writer.release()
    return root, sequence


@pytest.mark.parametrize('mode', ['minimal', 'fullmetric'])
def test_liquid_and_smoke_cli_raw_metrics_unchanged(liquid_case, tmp_path, mode):
    root, _ = liquid_case
    runs = {}
    for kind in ('unspecified', 'liquid', 'smoke'):
        out = tmp_path / f'{mode}_{kind}'
        runs[kind] = evaluate(build_parser().parse_args([
            '--gt_sample_dir', str(root), '--pred_sample_dir', str(root),
            '--output_dir', str(out), '--fluid_kind', kind, '--metric_mode', mode, '--legacy_totals',
        ]))
        saved = json.loads((out / 'sample_fluid_metrics.json').read_text())
        assert saved['fluid_total_score'] == (100 if kind == 'liquid' else None)
        assert 'fluid_total_score' in (out / 'per_object_fluid_metrics.csv').read_text()
    assert runs['liquid']['fluid_total_score_protocol'] == FLUID_TOTAL_SCORE_PROTOCOL
    for key in _skills():
        assert runs['liquid'][key] == runs['smoke'][key] == runs['unspecified'][key] == 1
    assert not runs['smoke']['fluid_total_score_valid']
    assert runs['liquid']['gt_rollout_coverage'] == 1


def test_prediction_cannot_get_perfect_total_by_truncating(liquid_case, tmp_path):
    root, _ = liquid_case
    meta = json.loads((root / 'metadata.json').read_text())
    meta['num_frames'] = 6  # GT goes beyond the four-frame prediction video.
    save_json(root / 'metadata.json', meta)
    for t in (4, 5):
        mask = np.zeros((64, 96), dtype=np.uint8)
        mask[20:50, 20+t*3:60+t*3] = 255
        assert cv2.imwrite(str(root / 'masks' / 'obj_0001' / f'{t:06d}.png'), mask)
    result = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(root), '--pred_video', str(root / 'render.mp4'),
        '--generated_masks_dir', str(root / 'masks'),
        '--output_dir', str(tmp_path / 'short'), '--fluid_kind', 'liquid', '--legacy_totals',
    ]))
    assert result['raw_iou_rollout_mean'] == 1
    assert result['gt_rollout_coverage'] == pytest.approx(3/5)
    assert result['fluid_total_score'] is None
    assert result['fluid_total_score_reason'] == 'incomplete_gt_rollout'


def test_static_pred_against_moving_gt_is_valid_zero_and_modes_agree(liquid_case):
    _, gt = liquid_case
    for pred in ([gt[0]] * len(gt), [np.zeros_like(gt[0])] * len(gt)):
        scores = []
        for mode in ('minimal', 'fullmetric'):
            _, summary = compute_fluid_sequence_metrics(pred, gt, 12, metric_mode=mode)
            result = _total(summary)
            assert result['fluid_total_score_valid']
            assert result['fluid_total_score'] == 0
            scores.append(result)
        assert scores[0] == scores[1]


def test_batch_liquid_and_smoke_override(liquid_case, tmp_path, monkeypatch):
    import evaluate_fluid_dataset as batch
    root, _ = liquid_case
    manifest = tmp_path / 'manifest.json'
    save_json(manifest, [
        {'name': kind, 'gt_sample_dir': str(root), 'pred_sample_dir': str(root), 'fluid_kind': kind}
        for kind in ('liquid', 'smoke', 'unspecified')
    ])
    out = tmp_path / 'batch'
    monkeypatch.setattr(sys, 'argv', ['evaluate_fluid_dataset.py', '--manifest', str(manifest),
        '--output_dir', str(out), '--fluid_kind', 'liquid', '--legacy_totals'])
    batch.main()
    saved = json.loads((out / 'dataset_fluid_summary.json').read_text())
    assert [row['fluid_total_score'] for row in saved] == [100, None, None]
    assert [row['fluid_total_score_valid'] for row in saved] == [True, False, False]


@pytest.mark.parametrize('mode', ['minimal', 'fullmetric'])
def test_unequal_fps_eligibility_uses_matched_observation_anchors(tmp_path, mode):
    # 3-frame GT at 24 fps: A, B, A. 2-frame prediction at 12 fps: A, B -> aligned indices [0, 0, 1].
    # Only matched interval is 0->2 where GT is A at both ends (0 observable matched GT changes).
    gt_dir = tmp_path / 'gt'
    gt_masks = gt_dir / 'masks' / 'obj_0001'
    gt_masks.mkdir(parents=True)
    save_json(gt_dir / 'metadata.json', {
        'fps': 24, 'width': 96, 'height': 64, 'num_frames': 3,
        'objects': [{'obj_id': 1, 'name': 'liquid'}],
    })
    mask_a = np.zeros((64, 96), dtype=np.uint8)
    mask_a[10:30, 10:30] = 255
    mask_b = np.zeros((64, 96), dtype=np.uint8)
    mask_b[20:40, 40:60] = 255
    for idx, mask in enumerate([mask_a, mask_b, mask_a]):
        assert cv2.imwrite(str(gt_masks / f'{idx:06d}.png'), mask)

    pred_video = tmp_path / 'pred_12fps.avi'
    writer = cv2.VideoWriter(str(pred_video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (96, 64))
    assert writer.isOpened()
    pred_masks = tmp_path / 'pred_masks' / 'obj_0001'
    pred_masks.mkdir(parents=True)
    for idx, mask in enumerate([mask_a, mask_b]):
        writer.write(np.repeat(mask[..., None], 3, axis=2))
        assert cv2.imwrite(str(pred_masks / f'{idx:06d}.png'), mask)
    writer.release()

    result = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_video', str(pred_video),
        '--generated_masks_dir', str(pred_masks.parent),
        '--output_dir', str(tmp_path / f'out_{mode}'),
        '--fluid_kind', 'liquid', '--metric_mode', mode,
    ]))
    assert result['fluid_total_score'] is None
    assert result['fluid_total_score_valid'] is False
    assert result['fluid_total_score_reason'] == 'no_gt_support_change'
    assert result['objects'][0]['fluid_score_gt_change_transition_count'] == 0


def test_unequal_fps_frozen_pred_on_changing_matched_gt_is_valid_zero(tmp_path):
    gt_dir = tmp_path / 'gt'
    gt_masks = gt_dir / 'masks' / 'obj_0001'
    gt_masks.mkdir(parents=True)
    save_json(gt_dir / 'metadata.json', {
        'fps': 24, 'width': 96, 'height': 64, 'num_frames': 3,
        'objects': [{'obj_id': 1, 'name': 'liquid'}],
    })
    mask_a = np.zeros((64, 96), dtype=np.uint8)
    mask_a[10:30, 10:30] = 255
    mask_b = np.zeros((64, 96), dtype=np.uint8)
    mask_b[20:40, 40:60] = 255
    for idx, mask in enumerate([mask_a, mask_a, mask_b]):
        assert cv2.imwrite(str(gt_masks / f'{idx:06d}.png'), mask)

    pred_video = tmp_path / 'pred_12fps.avi'
    writer = cv2.VideoWriter(str(pred_video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (96, 64))
    assert writer.isOpened()
    pred_masks = tmp_path / 'pred_masks' / 'obj_0001'
    pred_masks.mkdir(parents=True)
    for idx in range(2):
        writer.write(np.repeat(mask_a[..., None], 3, axis=2))
        assert cv2.imwrite(str(pred_masks / f'{idx:06d}.png'), mask_a)
    writer.release()

    result = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_video', str(pred_video),
        '--generated_masks_dir', str(pred_masks.parent),
        '--output_dir', str(tmp_path / 'out_frozen'),
        '--fluid_kind', 'liquid',
    ]))
    assert result['fluid_total_score'] == 0.0
    assert result['fluid_total_score_valid'] is True
    assert result['fluid_total_score_reason'] == 'ok'


def test_rollout_start_after_one_counts_only_rollout_gt_changes(tmp_path):
    gt_dir = tmp_path / 'gt'
    gt_masks = gt_dir / 'masks' / 'obj_0001'
    gt_masks.mkdir(parents=True)
    save_json(gt_dir / 'metadata.json', {
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 4,
        'objects': [{'obj_id': 1, 'name': 'liquid'}],
    })
    mask_a = np.zeros((64, 96), dtype=np.uint8)
    mask_a[10:30, 10:30] = 255
    mask_b = np.zeros((64, 96), dtype=np.uint8)
    mask_b[20:40, 40:60] = 255
    writer = cv2.VideoWriter(str(gt_dir / 'render.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 12, (96, 64))
    assert writer.isOpened()
    for idx, mask in enumerate([mask_a, mask_b, mask_b, mask_b]):
        assert cv2.imwrite(str(gt_masks / f'{idx:06d}.png'), mask)
        writer.write(np.repeat(mask[..., None], 3, axis=2))
    writer.release()

    result = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_sample_dir', str(gt_dir),
        '--output_dir', str(tmp_path / 'out_start2'),
        '--fluid_kind', 'liquid', '--rollout_start_frame', '2',
    ]))
    assert result['fluid_total_score'] is None
    assert result['fluid_total_score_reason'] == 'no_gt_support_change'


def test_fluid_rejects_duplicate_gt_object_ids_and_ambiguous_pred_names(tmp_path):
    gt_dir = tmp_path / 'gt'
    gt_dir.mkdir()
    save_json(gt_dir / 'metadata.json', {
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 2,
        'objects': [{'obj_id': 1, 'name': 'a'}, {'obj_id': 1, 'name': 'b'}],
    })
    with pytest.raises(ValueError, match='duplicate object IDs'):
        evaluate(build_parser().parse_args([
            '--gt_sample_dir', str(gt_dir), '--pred_sample_dir', str(gt_dir),
            '--output_dir', str(tmp_path / 'out_dup_id'),
        ]))
    save_json(gt_dir / 'metadata.json', {
        'fps': 12, 'width': 96, 'height': 64, 'num_frames': 2,
        'objects': [{'obj_id': 1, 'name': 'liquid'}, {'obj_id': 2, 'name': 'liquid'}],
    })
    with pytest.raises(ValueError, match='duplicate object name'):
        evaluate(build_parser().parse_args([
            '--gt_sample_dir', str(gt_dir), '--pred_sample_dir', str(gt_dir),
            '--output_dir', str(tmp_path / 'out_dup_name'),
        ]))

    # ID-only inputs with duplicate display names are valid when obj_ids are unique.
    masks_gt = gt_dir / 'masks'
    pred_masks = tmp_path / 'pred_masks'
    video = tmp_path / 'pred.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (96, 64))
    assert writer.isOpened()
    for frame_idx in range(2):
        writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
        for obj_id, x0 in ((1, 10), (2, 50)):
            mask = np.zeros((64, 96), dtype=bool)
            mask[16:40, x0 + frame_idx * 4:x0 + 16 + frame_idx * 4] = True
            for root in (masks_gt, pred_masks):
                obj_dir = root / f'obj_{obj_id:04d}'
                obj_dir.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(obj_dir / f'{frame_idx:06d}.png'), mask.astype(np.uint8) * 255)
    writer.release()
    result = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_video', str(video),
        '--generated_masks_dir', str(pred_masks),
        '--output_dir', str(tmp_path / 'out_id_only'),
        '--fluid_kind', 'liquid',
    ]))
    assert result['fluid_total_score'] == pytest.approx(100.0)


def test_fluid_exports_gt_mask_provenance_for_single_binary_and_fallback(tmp_path):
    gt_dir = tmp_path / 'blender_fluid'
    (gt_dir / 'render_assets').mkdir(parents=True)
    (gt_dir / 'frames' / 'mask').mkdir(parents=True)
    (gt_dir / 'frames' / 'fluid_mask').mkdir(parents=True)
    save_json(gt_dir / 'render_assets' / 'blender_manifest.json', {
        'resolution': [48, 32], 'fps': 12,
        'fluid': {'label': 'water'},
        'mask_ids': {'1': 'water'},
        'pass_outputs': {'mask': 'frames/mask'},
        'frames': [{'frame': 0}, {'frame': 1}],
    })
    save_json(gt_dir / 'frames' / 'fluid_mask' / 'metadata.json', {
        'annotation_status': 'pseudo_gt_requires_visual_review',
    })
    pred_masks = tmp_path / 'pred_masks' / 'obj_0001'
    pred_masks.mkdir(parents=True)
    video = tmp_path / 'pred.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (48, 32))
    assert writer.isOpened()
    for t in range(2):
        writer.write(np.zeros((32, 48, 3), dtype=np.uint8))
        seg = np.zeros((32, 48), dtype=np.uint8)
        seg[8:20, 8 + 4 * t:20 + 4 * t] = 1
        assert cv2.imwrite(str(gt_dir / 'frames' / 'mask' / f'frame_{t:04d}.png'), seg)
        assert cv2.imwrite(str(gt_dir / 'frames' / 'fluid_mask' / f'frame_{t:04d}.png'), (seg > 0).astype(np.uint8) * 255)
        assert cv2.imwrite(str(pred_masks / f'{t:06d}.png'), (seg > 0).astype(np.uint8) * 255)
    writer.release()

    single = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_video', str(video),
        '--generated_masks_dir', str(tmp_path / 'pred_masks'),
        '--output_dir', str(tmp_path / 'out_single'), '--fluid_kind', 'liquid',
    ]))
    assert single['gt_mask_layout'] == 'single_binary'
    assert single['gt_mask_dir'] == 'frames/fluid_mask'
    assert single['gt_mask_annotation_status'] == 'pseudo_gt_requires_visual_review'

    for png in (gt_dir / 'frames' / 'fluid_mask').glob('*.png'):
        png.unlink()
    fallback = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_dir), '--pred_video', str(video),
        '--generated_masks_dir', str(tmp_path / 'pred_masks'),
        '--output_dir', str(tmp_path / 'out_fallback'), '--fluid_kind', 'liquid',
    ]))
    assert fallback['gt_mask_layout'] == 'segmentation_id'
    assert fallback['gt_mask_dir'] == 'frames/mask'
    assert fallback['gt_mask_annotation_status'] is None


def test_protocol_input_validation_and_sam2_missing_propagation(tmp_path, monkeypatch):
    import types
    from mask_package import MASK_PACKAGE_FORMAT, resolve_mask_package
    from sam2_tracker import track_with_sam2
    from spatial_align import build_spatial_transform

    good = _skills()
    with pytest.raises(ValueError, match='integer'):
        compute_fluid_total_score(good, fluid_kind='liquid', gt_visible_frame_count=0.5, gt_change_transition_count=1)
    with pytest.raises(ValueError, match='bool'):
        compute_fluid_total_score(good, fluid_kind='liquid', gt_visible_frame_count=1, gt_change_transition_count=1, full_reference_coverage='false')
    bad_skill = {**good, 'raw_iou_rollout_mean': True}
    invalid = compute_fluid_total_score(
        bad_skill, fluid_kind='liquid', gt_visible_frame_count=1, gt_change_transition_count=1,
    )
    assert invalid['fluid_total_score'] is None
    assert invalid['fluid_total_score_valid'] is False
    assert invalid['fluid_total_score_reason'] == 'invalid_required_metric'

    with pytest.raises(ValueError, match='aspect_ratio_tolerance'):
        build_spatial_transform(64, 32, 64, 64, policy='strict', aspect_ratio_tolerance=float('nan'))

    pkg = tmp_path / 'pkg'
    (pkg / 'masks' / 'obj_0001').mkdir(parents=True)
    video = tmp_path / 'v.mp4'
    video.write_bytes(b'fake')
    from io_utils import file_sha256
    save_json(pkg / 'manifest.json', {
        'format': MASK_PACKAGE_FORMAT,
        'semantic_type': 'fluid',
        'source_video': {'sha256': file_sha256(video), 'frame_count': 1, 'fps': 'NaN', 'width': 32, 'height': 32},
        'mask_sequence': {'root': 'masks', 'frame_count': 1, 'fps': 12.0, 'width': 32, 'height': 32},
        'objects': [{'obj_id': 1, 'name': 'water'}],
    })
    with pytest.raises(ValueError, match='fps'):
        resolve_mask_package(pkg, source_video=video, frame_count=1, fps=12.0, width=32, height=32, object_ids=[1])

    # Missing SAM2 propagation output must raise instead of silently emitting an all-zero mask.
    import torch
    frames_dir = tmp_path / 'frames'
    frames_dir.mkdir()
    for idx in range(2):
        assert cv2.imwrite(str(frames_dir / f'{idx:06d}.png'), np.zeros((16, 16, 3), dtype=np.uint8))

    class _FakePredictor:
        def init_state(self, video_path):
            return {}
        def add_new_mask(self, state, **kwargs):
            return None
        def propagate_in_video(self, state):
            yield 0, [1], [torch.ones((1, 16, 16), dtype=torch.float32)]  # omits frame 1

    fake_sam2 = types.ModuleType('sam2')
    fake_build = types.ModuleType('sam2.build_sam')
    fake_build.build_sam2_video_predictor = lambda *a, **kw: _FakePredictor()
    monkeypatch.setitem(sys.modules, 'sam2', fake_sam2)
    monkeypatch.setitem(sys.modules, 'sam2.build_sam', fake_build)
    with pytest.raises(RuntimeError, match='omitted output'):
        track_with_sam2(
            frames_dir,
            {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt',
            model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_out',
            device='cpu',
        )

    # Non-finite mask_threshold, logit cardinality mismatch, and NaN logits must all fail.
    with pytest.raises(ValueError, match='mask_threshold'):
        track_with_sam2(
            frames_dir, {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_nan_thresh',
            mask_threshold=float('nan'), device='cpu',
        )

    class _BadCardinalityPredictor(_FakePredictor):
        def propagate_in_video(self, state):
            yield 0, [1, 2], [torch.ones((1, 16, 16), dtype=torch.float32)]

    fake_build.build_sam2_video_predictor = lambda *a, **kw: _BadCardinalityPredictor()
    with pytest.raises(RuntimeError, match='object IDs'):
        track_with_sam2(
            frames_dir, {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_card', device='cpu',
        )

    class _NaNLogitsPredictor(_FakePredictor):
        def propagate_in_video(self, state):
            yield 0, [1], [torch.full((1, 16, 16), float('nan'), dtype=torch.float32)]
            yield 1, [1], [torch.ones((1, 16, 16), dtype=torch.float32)]

    fake_build.build_sam2_video_predictor = lambda *a, **kw: _NaNLogitsPredictor()
    with pytest.raises(RuntimeError, match='non-finite'):
        track_with_sam2(
            frames_dir, {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_nan_logits', device='cpu',
        )

    class _DupObjPredictor(_FakePredictor):
        def propagate_in_video(self, state):
            yield 0, [1, 1], [torch.ones((1, 16, 16)), -torch.ones((1, 16, 16))]

    fake_build.build_sam2_video_predictor = lambda *a, **kw: _DupObjPredictor()
    with pytest.raises(RuntimeError, match='duplicate output'):
        track_with_sam2(
            frames_dir, {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_dup_obj', device='cpu',
        )

    class _DupFramePredictor(_FakePredictor):
        def propagate_in_video(self, state):
            yield 0, [1], [torch.ones((1, 16, 16))]
            yield 0, [1], [-torch.ones((1, 16, 16))]

    fake_build.build_sam2_video_predictor = lambda *a, **kw: _DupFramePredictor()
    with pytest.raises(RuntimeError, match='duplicate outputs for frame'):
        track_with_sam2(
            frames_dir, {1: np.ones((16, 16), dtype=bool)},
            checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
            output_mask_dir=tmp_path / 'sam2_dup_frame', device='cpu',
        )

    # 1-pixel-high canvas (1, 5) with (1, 1, 5) logits must keep spatial height instead of squeezing to (5,).
    thin_dir = tmp_path / 'thin_frames'
    thin_dir.mkdir()
    assert cv2.imwrite(str(thin_dir / '000000.png'), np.zeros((1, 5, 3), dtype=np.uint8))

    class _ThinPredictor(_FakePredictor):
        def propagate_in_video(self, state):
            yield 0, [1], [torch.ones((1, 1, 5), dtype=torch.float32)]

    fake_build.build_sam2_video_predictor = lambda *a, **kw: _ThinPredictor()
    thin_masks = track_with_sam2(
        thin_dir, {1: np.ones((1, 5), dtype=bool)},
        checkpoint=tmp_path / 'ckpt.pt', model_cfg='cfg.yaml',
        output_mask_dir=tmp_path / 'sam2_thin', device='cpu',
    )
    assert thin_masks[1][0].shape == (1, 5) and bool(thin_masks[1][0].all())

    # Mask packages must reject fractional integer counts and duplicate object IDs.
    save_json(pkg / 'manifest.json', {
        'format': MASK_PACKAGE_FORMAT,
        'semantic_type': 'fluid',
        'source_video': {'sha256': file_sha256(video), 'frame_count': 1, 'fps': 12.0, 'width': 32, 'height': 32},
        'mask_sequence': {'root': 'masks', 'frame_count': 1.9, 'fps': 12.0, 'width': 32, 'height': 32},
        'objects': [{'obj_id': 1, 'name': 'water'}],
    })
    with pytest.raises(ValueError, match='integer'):
        resolve_mask_package(pkg, source_video=video, frame_count=1, fps=12.0, width=32, height=32, object_ids=[1])

    save_json(pkg / 'manifest.json', {
        'format': MASK_PACKAGE_FORMAT,
        'semantic_type': 'fluid',
        'source_video': {'sha256': file_sha256(video), 'frame_count': 1, 'fps': 12.0, 'width': 32, 'height': 32},
        'mask_sequence': {'root': 'masks', 'frame_count': 1, 'fps': 12.0, 'width': 32, 'height': 32},
        'objects': [{'obj_id': 1, 'name': 'water'}, {'obj_id': 1, 'name': 'dup'}],
    })
    with pytest.raises(ValueError, match='duplicate object IDs'):
        resolve_mask_package(pkg, source_video=video, frame_count=1, fps=12.0, width=32, height=32, object_ids=[1])


def test_fluid_canonical_provenance_and_null_name_matching(tmp_path):
    from io_utils import match_annotated_prediction_objects

    # JSON null names must be treated as absent, falling back to ID matching.
    mapping = match_annotated_prediction_objects(
        [{'obj_id': 1, 'name': None}],
        [{'obj_id': 9, 'name': None}, {'obj_id': 1, 'name': 'water'}],
    )
    assert mapping == {1: 1}

    # Canonical segmentation_id without segmentation_dir exports 'segmentation'.
    gt_seg = tmp_path / 'gt_seg'
    (gt_seg / 'segmentation').mkdir(parents=True)
    save_json(gt_seg / 'metadata.json', {
        'fps': 12, 'width': 32, 'height': 32, 'num_frames': 2,
        'mask_layout': 'segmentation_id',
        'objects': [{'obj_id': 1, 'name': 'water', 'segmentation_id': 2}],
    })
    pred_masks = tmp_path / 'pm' / 'obj_0001'
    pred_masks.mkdir(parents=True)
    video = tmp_path / 'v.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 12, (32, 32))
    assert writer.isOpened()
    for t in range(2):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        seg = np.zeros((32, 32), dtype=np.uint8)
        seg[8:18, 8 + 3 * t:18 + 3 * t] = 2
        assert cv2.imwrite(str(gt_seg / 'segmentation' / f'{t:06d}.png'), seg)
        assert cv2.imwrite(str(pred_masks / f'{t:06d}.png'), (seg == 2).astype(np.uint8) * 255)
    writer.release()
    res_seg = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_seg), '--pred_video', str(video),
        '--generated_masks_dir', str(tmp_path / 'pm'),
        '--output_dir', str(tmp_path / 'out_seg'), '--fluid_kind', 'liquid',
    ]))
    assert res_seg['gt_mask_layout'] == 'segmentation_id'
    assert res_seg['gt_mask_dir'] == 'segmentation'

    # Single-binary with empty nested fluid_mask_metadata falls back to top-level annotation_status.
    gt_bin = tmp_path / 'gt_bin'
    (gt_bin / 'custom_masks').mkdir(parents=True)
    save_json(gt_bin / 'metadata.json', {
        'fps': 12, 'width': 32, 'height': 32, 'num_frames': 2,
        'mask_layout': 'single_binary',
        'fluid_mask_dir': 'custom_masks',
        'fluid_mask_metadata': {},
        'annotation_status': 'reviewed',
        'objects': [{'obj_id': 1, 'name': 'water'}],
    })
    for t in range(2):
        m = np.zeros((32, 32), dtype=np.uint8)
        m[8:18, 8 + 3 * t:18 + 3 * t] = 255
        assert cv2.imwrite(str(gt_bin / 'custom_masks' / f'{t:06d}.png'), m)
    res_bin = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_bin), '--pred_video', str(video),
        '--generated_masks_dir', str(tmp_path / 'pm'),
        '--output_dir', str(tmp_path / 'out_bin'), '--fluid_kind', 'liquid',
    ]))
    assert res_bin['gt_mask_layout'] == 'single_binary'
    assert res_bin['gt_mask_dir'] == 'custom_masks'
    assert res_bin['gt_mask_annotation_status'] == 'reviewed'

    # Blender single_binary manifest with top-level annotation_status and no sidecar preserves status.
    gt_blend = tmp_path / 'gt_blend_top_status'
    (gt_blend / 'render_assets').mkdir(parents=True)
    (gt_blend / 'frames' / 'fluid_mask').mkdir(parents=True)
    save_json(gt_blend / 'render_assets' / 'blender_manifest.json', {
        'resolution': [32, 32], 'fps': 12,
        'fluid': {'label': 'water'},
        'mask_ids': {'1': 'water'},
        'pass_outputs': {'mask': 'frames/mask'},
        'annotation_status': 'pseudo_gt_requires_visual_review',
        'frames': [{'frame': 0}, {'frame': 1}],
    })
    for t in range(2):
        m = np.zeros((32, 32), dtype=np.uint8)
        m[8:18, 8 + 3 * t:18 + 3 * t] = 255
        assert cv2.imwrite(str(gt_blend / 'frames' / 'fluid_mask' / f'frame_{t:04d}.png'), m)
    res_blend = evaluate(build_parser().parse_args([
        '--gt_sample_dir', str(gt_blend), '--pred_video', str(video),
        '--generated_masks_dir', str(tmp_path / 'pm'),
        '--output_dir', str(tmp_path / 'out_blend_top'), '--fluid_kind', 'liquid',
    ]))
    assert res_blend['gt_mask_layout'] == 'single_binary'
    assert res_blend['gt_mask_annotation_status'] == 'pseudo_gt_requires_visual_review'
