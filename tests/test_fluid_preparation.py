"""Preparation contract tests without loading SAM2 or downloading weights."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam2_tracker import track_with_sam2
from tools import generate_visible_fluid_masks_sam2 as pseudo


@pytest.mark.parametrize('prompt_mode', ['mask', 'box'])
def test_empty_first_prompt_rejected_before_model_loading(tmp_path, prompt_mode):
    with pytest.raises(ValueError, match='appearing later'):
        track_with_sam2(tmp_path, {1: np.zeros((32, 32), dtype=bool)},
                        tmp_path / 'absent.pt', 'unused', tmp_path / 'out', prompt_mode)


def test_pseudo_mask_propagation_honors_requested_device(tmp_path, monkeypatch):
    rgb_dir = tmp_path / 'frames' / 'rgb'
    rgb_dir.mkdir(parents=True)
    assert cv2.imwrite(str(rgb_dir / '000000.png'), np.zeros((32, 32, 3), dtype=np.uint8))
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'fixture')
    prompt = tmp_path / 'prompt.json'
    prompt.write_text(json.dumps({'points': [[10, 10]], 'labels': [1]}))
    mask = np.ones((32, 32), dtype=bool)
    monkeypatch.setattr(pseudo, '_first_frame_mask', lambda *args: (mask, [1.], [1024]))
    calls = []
    def tracker(*args, **kwargs):
        calls.append(kwargs['device'])
        return {1: [mask]}
    monkeypatch.setattr(pseudo, 'track_with_sam2', tracker)
    args = pseudo.build_parser().parse_args([
        '--sample_dir', str(tmp_path), '--checkpoint', str(checkpoint),
        '--prompt_json', str(prompt), '--output_dir', str(tmp_path / 'masks'),
        '--preview_dir', str(tmp_path / 'qc'), '--device', 'cpu',
    ])
    metadata = pseudo.generate(args)
    assert calls == ['cpu']
    assert metadata['device'] == 'cpu'
    assert metadata['annotation_status'] == 'pseudo_gt_requires_visual_review'
    assert len(metadata['checkpoint_sha256']) == 64
