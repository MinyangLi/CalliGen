"""Meaningful CPU checks for split isolation, audit integrity, and metric semantics."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from experiment.EXP04.data import (STYLES, StylePairs, file_sha256, fixed_probes,
                                   read_manifest, source_schedule, validate_sources)
from experiment.EXP04.evaluate import evaluate_model, foreground_distances, relative_quality, retention_pass


@pytest.fixture
def config(tmp_path):
    characters = tmp_path / "characters.json"
    characters.write_text(json.dumps(list("abcdef")))
    c = {"character_file": str(characters), "styles": {}, "sampling": {
        "steps": 32, "seed": 42, "time_scale": 1000., "method": "euler"}}
    pixels = np.full((512, 512), 255, dtype=np.uint8)
    pixels[50:460, 255:258] = 0
    for style in STYLES:
        root = tmp_path / style
        root.mkdir()
        checkpoint = root / "teacher.pt"
        checkpoint.write_bytes(style.encode())
        rows = []
        pools = {"train": list("ab"), "val": list("cd"), "test": list("ef")}
        for split, chars in pools.items():
            for index, text in enumerate((chars[0], "".join(chars))):
                row = {"split": split, "text": text}
                for kind in ("source", "target"):
                    path = root / f"{split}_{index}_{kind}.png"
                    Image.fromarray(pixels).save(path)
                    row[kind] = path.name
                    row[kind + "_sha256"] = file_sha256(path)
                rows.append(row)
        (root / "manifest.json").write_text(json.dumps({"characters": pools, "samples": rows, "size": 512}))
        c["styles"][style] = {"dataset_root": str(root), "checkpoint": str(checkpoint),
                              "checkpoint_sha256": file_sha256(checkpoint)}
    return c


def test_data_audit_and_filter_do_not_copy_assets(config):
    report = validate_sources(config, full=True, enforce_counts=False)
    assert report["passed"]
    assert report["styles"]["wenkai"]["images_hashed"] == 12
    ds = StylePairs(config, "wenkai", "train")
    item = ds[0]
    assert item["condition"].shape == (1, 512, 512)
    assert item["source_style"] == "wenkai" and item["style_id"] == 0
    assert set(r["text"] for r in ds.rows) == {"a", "ab"}
    assert fixed_probes(StylePairs(config, "wenkai", "val"), 1) == [0, 1]
    with pytest.raises(ValueError, match="Only training"):
        StylePairs(config, "wenkai", "val", augment=True)


def test_cross_font_character_leakage_rejected(config):
    root = Path(config["styles"]["xingshu"]["dataset_root"])
    path = root / "manifest.json"
    m = json.loads(path.read_text())
    m["characters"]["train"], m["characters"]["val"] = m["characters"]["val"], m["characters"]["train"]
    for row in m["samples"]:
        row["split"] = {"train": "val", "val": "train", "test": "test"}[row["split"]]
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="changes split across fonts"):
        validate_sources(config, full=False, enforce_counts=False)


def test_image_hash_corruption_rejected(config):
    ds = StylePairs(config, "caoshu", "train")
    (ds.root / ds.rows[0]["source"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="source image changed"):
        validate_sources(config, full=True, enforce_counts=False)


def test_manifest_path_escape_rejected(config):
    root = Path(config["styles"]["wenkai"]["dataset_root"])
    path = root / "manifest.json"
    m = json.loads(path.read_text())
    m["samples"][0]["source"] = "../outside.png"
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="escapes source"):
        read_manifest(config, "wenkai")


def test_source_schedule_is_half_own_quarter_other():
    for style in STYLES:
        schedule = source_schedule(style)
        assert len(schedule) == 8 and schedule.count(style) == 4
        assert all(schedule.count(s) == 2 for s in STYLES if s != style)
    with pytest.raises(ValueError):
        source_schedule("wenkai", 3)


def test_evaluate_exact_counts_and_restores_mode(config, monkeypatch):
    import experiment.EXP04.evaluate as module
    calls = []
    def identity(model, condition, config, style, names, namespace, multistyle=True):
        calls.append((style, namespace, list(names)))
        return condition
    monkeypatch.setattr(module, "sample_model", identity)
    model = torch.nn.Identity().train()
    report = evaluate_model(model, config, "wenkai", "val", "cpu", batch_size=1)
    assert report["count"] == 2 and report["group_counts"] == {"single": 1, "multi": 1}
    assert report["metrics"]["l1"] == 0
    assert report["metrics"]["ssim"] == pytest.approx(1)
    assert report["metrics"]["geometry_f1"] == pytest.approx(1)
    assert model.training and all(call[1] == "val" for call in calls)


def test_foreground_distances_and_retention_boundaries():
    white = Image.fromarray(np.full((32, 32), 255, dtype=np.uint8))
    a = np.asarray(white).copy()
    a[10:20, 10:12] = 0
    ink = Image.fromarray(a)
    distances = foreground_distances(ink, [ink, white])
    assert distances == [0., 1.]
    teacher = {"l1": .02, "ssim": .96, "ink_iou": .85, "geometry_f1": .9}
    assert retention_pass(relative_quality(teacher, teacher))
    bad = {**teacher, "l1": .0211}
    assert not retention_pass(relative_quality(bad, teacher))


def test_review_gate_requires_current_complete_panels(config, tmp_path, monkeypatch):
    import experiment.EXP04.audit as audit
    config["log_dir"] = str(tmp_path)
    baseline_path = tmp_path / "teacher_baseline.json"
    panel = tmp_path / "panel.png"
    panel.write_bytes(b"review image")
    baseline = {"cross_probe": {"panels": [{"path": str(panel), "sha256": file_sha256(panel)}]}}
    baseline_path.write_text(json.dumps(baseline))
    monkeypatch.setattr(audit, "validate_reference", lambda c, report, split: report)
    with pytest.raises(RuntimeError, match="pending"):
        audit.require_teacher_review(config)
    review = {"passed": True, "baseline_sha256": file_sha256(baseline_path),
              "reviewed_panels": {}, "observations": ["Reviewed output structure and brush styles."]}
    review_path = tmp_path / "teacher_review.json"
    review_path.write_text(json.dumps(review))
    with pytest.raises(RuntimeError, match="every current panel"):
        audit.require_teacher_review(config)
    review["reviewed_panels"] = {str(panel): file_sha256(panel)}
    review_path.write_text(json.dumps(review))
    assert audit.require_teacher_review(config) == baseline
    baseline_path.write_text(json.dumps(baseline) + "\n")
    with pytest.raises(RuntimeError, match="another baseline"):
        audit.require_teacher_review(config)
