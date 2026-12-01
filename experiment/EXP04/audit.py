#!/usr/bin/env python3
"""Frozen-teacher validation and cross-skeleton review gate before EXP04 training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
from PIL import Image
import torch

from experiment.EXP01.fm import image_from_tensor
from experiment.EXP02.common import hard_geometry_f1
from experiment.EXP04.common import load_config, now, save_json
from experiment.EXP04.data import STYLES, StylePairs, file_sha256, fixed_probes, validate_sources
from experiment.EXP04.evaluate import contact_sheets, evaluate_model, load_teacher, sample_model


def reference_identity(config, split):
    return {"split": split, "character_sha256": file_sha256(config["character_file"]),
            "sampling": config["sampling"],
            "teachers": {s: file_sha256(config["styles"][s]["checkpoint"]) for s in STYLES},
            "manifests": {s: file_sha256(Path(config["styles"][s]["dataset_root"]) / "manifest.json") for s in STYLES}}


def validate_reference(config, report, split):
    if report.get("split") != split or report.get("identity") != reference_identity(config, split):
        raise ValueError("Teacher reference belongs to different weights/data/sampling")
    if not report.get("automatic_pass") or set(report.get("teachers", {})) != set(STYLES):
        raise ValueError("Teacher reference is incomplete or failed")
    expected_count = 425 if split == "val" else 426
    if any(report["teachers"][s][split].get("count") != expected_count for s in STYLES):
        raise ValueError("Teacher reference does not cover the full split")
    records = report["cross_probe"]["records"]
    keys = {(r["source_style"], r["name"], r["target_style"]) for r in records}
    if len(records) != 270 or len(keys) != 270:
        raise ValueError("Teacher cross-skeleton reference is incomplete or duplicated")
    if any(sum(r["source_style"] == q and r["target_style"] == s for r in records) != 30
           for q in STYLES for s in STYLES):
        raise ValueError("Teacher cross-skeleton matrix coverage differs")
    if not report["cross_probe"]["panels"]:
        raise ValueError("Teacher reference has no review panels")
    for record in records:
        if file_sha256(record["path"]) != record["sha256"]:
            raise ValueError("Teacher reference image changed")
    for panel in report["cross_probe"]["panels"]:
        if file_sha256(panel["path"]) != panel["sha256"]:
            raise ValueError("Teacher reference review panel changed")
    return report


@torch.inference_mode()
def build_teacher_reference(config, split, device, batch_size=2, sources=None):
    """Test references are only built by final evaluation, never the training audit."""
    if split not in ("val", "test"):
        raise ValueError("Teacher reference split must be val or test")
    device = torch.device(device)
    cache = Path(config["data_root"]) / "teacher_cache" / split
    cache.mkdir(parents=True, exist_ok=True)
    log = Path(config["log_dir"])
    started = time.monotonic()
    report = {"created_at": now(), "split": split, "identity": reference_identity(config, split),
              "teachers": {}, "cross_probe": {"records": [], "panels": []},
              "automatic_pass": False, "visual_review_pending": True}
    if sources is not None:
        report["sources"] = sources
    # Source tensors are a small fixed review subset; all targets use identical noise names.
    probes = {s: StylePairs(config, s, split) for s in STYLES}
    chosen = {s: fixed_probes(dataset) for s, dataset in probes.items()}
    for target_style in STYLES:
        save_json(log / "audit_status.json", {"phase": "teacher_metrics", "split": split, "teacher": target_style, "at": now()})
        model = load_teacher(config, target_style, device)
        report["teachers"][target_style] = {"checkpoint_sha256": config["styles"][target_style]["checkpoint_sha256"],
            split: evaluate_model(model, config, target_style, split, device, multistyle=False, batch_size=batch_size)}
        for source_style in STYLES:
            dataset = probes[source_style]
            for start in range(0, len(chosen[source_style]), batch_size):
                indices = chosen[source_style][start:start + batch_size]
                items = [dataset[i] for i in indices]
                condition = torch.stack([item["condition"] for item in items]).to(device)
                names = [f"{source_style}:{item['name']}" for item in items]
                output = sample_model(model, condition, config, target_style, names, f"cross:{split}", multistyle=False)
                if not torch.isfinite(output).all():
                    raise FloatingPointError("Teacher generated non-finite cross-skeleton output")
                geometry = hard_geometry_f1(output, condition)
                for j, (index, item) in enumerate(zip(indices, items)):
                    image = image_from_tensor(output[j])
                    key = hashlib.sha256(names[j].encode()).hexdigest()[:20]
                    path = cache / source_style / key / f"{target_style}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(path)
                    report["cross_probe"]["records"].append({"source_style": source_style, "target_style": target_style,
                        "index": index, "name": item["name"], "text": item["text"], "noise_name": names[j],
                        "path": str(path), "sha256": file_sha256(path), "geometry_f1": geometry[j],
                        "blank": not bool((np.asarray(image) < 128).any())})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    records = report["cross_probe"]["records"]
    by_key = {(r["source_style"], r["name"], r["target_style"]): r for r in records}
    for source_style in STYLES:
        sheet_rows = []
        for index in chosen[source_style]:
            item = probes[source_style][index]
            images = [image_from_tensor(item["condition"])]
            for target_style in STYLES:
                with Image.open(by_key[(source_style, item["name"], target_style)]["path"]) as image:
                    images.append(image.copy())
            sheet_rows.append((item["text"], images))
        report["cross_probe"]["panels"].extend(contact_sheets(sheet_rows, log / f"teacher_{split}_panels", source_style, ("input", *STYLES)))
    report["cross_probe"]["matrix"] = {}
    for source in STYLES:
        for target in STYLES:
            rows = [r for r in records if r["source_style"] == source and r["target_style"] == target]
            report["cross_probe"]["matrix"][f"{source}->{target}"] = {
                "count": len(rows), "blank_count": sum(r["blank"] for r in rows),
                "geometry_f1": float(np.mean([r["geometry_f1"] for r in rows]))}
    report["automatic_pass"] = len(records) == 270 and not any(r["blank"] for r in records)
    report["seconds"] = time.monotonic() - started
    report["cross_probe"]["note"] = "Nonblank/finite checks do not establish style identity or semantic skeleton correctness. Review every panel."
    return report


def require_teacher_review(config):
    log = Path(config["log_dir"])
    baseline_path = log / "teacher_baseline.json"
    baseline = validate_reference(config, json.loads(baseline_path.read_text()), "val")
    review_path = log / "teacher_review.json"
    if not review_path.is_file():
        raise RuntimeError("Teacher cross-skeleton visual review is pending")
    review = json.loads(review_path.read_text())
    if review.get("baseline_sha256") != file_sha256(baseline_path) or review.get("passed") is not True:
        raise RuntimeError("Teacher review is failed or refers to another baseline")
    expected = {p["path"]: p["sha256"] for p in baseline["cross_probe"]["panels"]}
    if review.get("reviewed_panels") != expected or not review.get("observations"):
        raise RuntimeError("Teacher review must cover every current panel and record observations")
    return baseline


def ensure_test_reference(config, device, batch_size=2):
    path = Path(config["log_dir"]) / "teacher_test.json"
    if path.exists():
        return validate_reference(config, json.loads(path.read_text()), "test")
    report = build_teacher_reference(config, "test", device, batch_size)
    save_json(path, report)
    if not report["automatic_pass"]:
        raise RuntimeError("Teacher test reference contains blank outputs")
    return report


def main(args):
    config = load_config(args.config)
    torch.set_num_threads(4)
    log = Path(config["log_dir"])
    log.mkdir(parents=True, exist_ok=True)
    sources = validate_sources(config, full=True)
    save_json(log / "data_report.json", sources)
    if args.data_only:
        print(json.dumps(sources, ensure_ascii=False, indent=2), flush=True)
        return
    path = log / "teacher_baseline.json"
    if path.exists():
        report = validate_reference(config, json.loads(path.read_text()), "val")
    else:
        report = build_teacher_reference(config, "val", args.device, args.batch_size, sources)
        save_json(path, report)
    save_json(log / "audit_status.json", {"phase": "visual_review_pending", "automatic_pass": report["automatic_pass"], "at": now()})
    print(json.dumps({"baseline": str(path), "automatic_pass": report["automatic_pass"],
                      "visual_review_pending": True, "panels": report["cross_probe"]["panels"]}, ensure_ascii=False), flush=True)
    if not report["automatic_pass"]:
        raise RuntimeError("Teacher cross-skeleton automatic checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--data-only", action="store_true")
    main(parser.parse_args())
