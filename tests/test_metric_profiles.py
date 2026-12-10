"""Exercise single/batch evaluator exports and --no_legacy_totals."""

import importlib
import json
import sys

import numpy as np
import pytest

from test_point_support import _fixture as point_fixture
from test_spatial_evaluator_integration import _make_spatial_fixture
from metrics_softbody import compute_softbody_sequence_metrics


def _assert_raw_equal(observables, totals):
    # Compare every raw field, including nested per-object observations.
    for key, value in observables.items():
        if key == "legacy_totals_enabled":
            assert value is False and totals[key] is True
        elif isinstance(value, dict):
            _assert_raw_equal(value, totals[key])
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            assert len(value) == len(totals[key])
            for left, right in zip(value, totals[key]):
                _assert_raw_equal(left, right)
        else:
            assert json.dumps(value, sort_keys=True) == json.dumps(totals[key], sort_keys=True), key


@pytest.mark.parametrize("material", ["rigid", "softbody", "fluid"])
@pytest.mark.parametrize("batch", [False, True])
def test_totals_default_and_opt_out_preserve_raw_metrics_and_exports(tmp_path, monkeypatch, material, batch):
    if material == "rigid":
        gt, video, masks, tracks = point_fixture(tmp_path)
        item = dict(gt_sample_dir=str(gt), pred_video=str(video),
                    generated_masks_dir=str(masks), pred_tracks_dir=str(tracks))
        extra = ["--metrics", "mask", "ate"]
        # Batch uses its default query count, so provide that many tracks.
        if batch:
            from metrics_point import sample_mask_points
            from io_utils import read_mask
            mask = read_mask(gt / "masks" / "obj_0001" / "000000.png")
            points = sample_mask_points(mask, 20)
            np.save(tracks / "obj_0001.npy", np.repeat(points[:, None, :], 3, axis=1))
        else:
            extra += ["--ate_points", "2"]
    else:
        gt, video, masks = _make_spatial_fixture(tmp_path)
        item = dict(gt_sample_dir=str(gt), pred_video=str(video), generated_masks_dir=str(masks))
        extra = ["--spatial_policy", "letterbox"]
        if material == "fluid":
            extra += ["--fluid_kind", "liquid"]
    single_name = {"rigid": "evaluate_rigidbench", "softbody": "evaluate_softbody", "fluid": "evaluate_fluid"}[material]
    batch_name = {"rigid": "evaluate_dataset", "softbody": "evaluate_softbody_dataset", "fluid": "evaluate_fluid_dataset"}[material]
    filename = "sample_metrics.json" if material == "rigid" else f"sample_{material}_metrics.json"
    outputs = []
    for mode in ("disabled", "default", "explicit"):
        output = tmp_path / mode
        flags = {"disabled": ["--no_legacy_totals"], "default": [], "explicit": ["--legacy_totals"]}[mode]
        enabled = mode != "disabled"
        if batch:
            manifest = tmp_path / "manifest.json"
            manifest.write_text(json.dumps([dict(item, name="case")]))
            monkeypatch.setattr(sys, "argv", [batch_name, "--manifest", str(manifest),
                                             "--output_dir", str(output), *extra, *flags])
            importlib.import_module(batch_name).main()
            sample_path = output / "case" / filename
            csv_name = "dataset_summary.csv" if material == "rigid" else f"dataset_{material}_summary.csv"
            assert (f"{material}_total_score" in (output / csv_name).read_text()) == enabled
        else:
            module = importlib.import_module(single_name)
            args = [arg for key, value in item.items() for arg in ("--" + key, value)]
            module.evaluate(module.build_parser().parse_args([*args, "--output_dir", str(output), *extra, *flags]))
            sample_path = output / filename
        outputs.append(json.loads(sample_path.read_text()))
    observables, totals, explicit = outputs
    assert f"{material}_total_score" not in observables
    assert f"{material}_total_score_protocol" not in observables
    assert totals[f"{material}_total_score_valid"]
    assert totals[f"{material}_total_score"] is not None
    assert totals == explicit
    assert "mask_dynamics" not in totals
    for obj in observables["objects"]:
        assert not any(key.startswith(material + "_") and "score" in key for key in obj)
    _assert_raw_equal(observables, totals)
    if material == "rigid":
        assert observables["ate_fixed_support_skill_rollout"] is not None


def test_softbody_direct_api_defaults_to_totals_and_supports_opt_out():
    mask = np.zeros((32, 32), bool)
    mask[8:24, 8:24] = True
    _, default = compute_softbody_sequence_metrics([mask] * 3, [mask] * 3, 12)
    _, legacy = compute_softbody_sequence_metrics([mask] * 3, [mask] * 3, 12, include_legacy_totals=True)
    _, observables = compute_softbody_sequence_metrics([mask] * 3, [mask] * 3, 12, include_legacy_totals=False)
    assert "softbody_total_score" not in observables
    assert default["softbody_total_score"] == 100
    # Unavailable event diagnostics contain NaN; compare their serialized form.
    assert json.dumps(default, sort_keys=True) == json.dumps(legacy, sort_keys=True)
    _assert_raw_equal(observables, default)
