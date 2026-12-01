#!/usr/bin/env python3
"""Full held-out metrics and same-skeleton style comparisons for EXP04."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from experiment.EXP01.fm import EvalShard, build_model, image_from_tensor, sample as teacher_sample
from experiment.EXP02.common import METRICS, all_metrics, hard_geometry_f1
from experiment.EXP04.data import STYLES, StylePairs, file_sha256, fixed_probes


def sample_model(model, condition, config, style, names, namespace, multistyle=True):
    settings = config["sampling"]
    kwargs = dict(steps=settings["steps"], seed=settings["seed"], names=names,
                  namespace=namespace, time_scale=settings["time_scale"])
    if multistyle:
        from calligen.multistyle import sample
        return sample(model, condition, style_ids=torch.full((len(condition),), STYLES.index(style),
                      dtype=torch.long, device=condition.device), **kwargs)
    return teacher_sample(model, condition, **kwargs)


def load_teacher(config, style, device):
    settings = config["styles"][style]
    if file_sha256(settings["checkpoint"]) != settings["checkpoint_sha256"]:
        raise ValueError(f"{style}: teacher hash differs")
    checkpoint = torch.load(settings["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != "cfm_pixel_unet" or checkpoint["style"]["id"] != style:
        raise ValueError(f"{style}: teacher model identity differs")
    if checkpoint["sampling"] != config["sampling"]:
        raise ValueError(f"{style}: teacher sampling differs")
    if checkpoint["preprocess"].get("size") != 512 or checkpoint["preprocess"].get("channels") != 1:
        raise ValueError(f"{style}: teacher preprocessing differs")
    actual_manifest = file_sha256(Path(settings["dataset_root"]) / "manifest.json")
    if checkpoint.get("manifest_sha256") != actual_manifest:
        raise ValueError(f"{style}: teacher training dataset provenance differs")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def evaluate_model(model, config, style, split, device, multistyle=True, batch_size=4,
                   rank=0, world=1, return_rows=False):
    """Exactly-once sharded evaluation; all ranks return identical global metrics."""
    if split not in ("val", "test"):
        raise ValueError("Only validation/test evaluation is allowed")
    if return_rows and world != 1:
        raise ValueError("Per-example CSV records require a single-process evaluator")
    device = torch.device(device)
    dataset = StylePairs(config, style, split)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=EvalShard(dataset, rank, world), num_workers=0)
    # Unequal evaluation shards must not trigger DDP forward collectives.
    model = model.module if hasattr(model, "module") else model
    was_training = model.training
    model.eval()
    totals = torch.zeros((3, len(METRICS) + 1), dtype=torch.float64, device=device)
    records = []
    try:
        for batch in loader:
            condition = batch["condition"].to(device)
            output = sample_model(model, condition, config, style, batch["name"], split, multistyle)
            if not torch.isfinite(output).all():
                raise FloatingPointError("Non-finite evaluation output")
            rows = all_metrics(output, batch["target"], condition)
            for name, text, row in zip(batch["name"], batch["text"], rows):
                values = torch.tensor([row[key] for key in METRICS] + [1.], device=device, dtype=torch.float64)
                totals[0] += values
                totals[1 if len(text) == 1 else 2] += values
                if return_rows:
                    records.append({"name": name, "text": text, **row})
        if world > 1:
            if not dist.is_initialized() or dist.get_world_size() != world:
                raise RuntimeError("Distributed evaluator world mismatch")
            dist.all_reduce(totals)
        values = totals.cpu().tolist()
        if int(values[0][-1]) != len(dataset):
            raise AssertionError("Evaluation lost or duplicated examples")
        def means(group):
            if group[-1] == 0:
                raise ValueError("Evaluation group is empty")
            return {key: group[i] / group[-1] for i, key in enumerate(METRICS)}
        result = {"count": len(dataset), "sampling_steps": config["sampling"]["steps"],
                  "metrics": means(values[0]), "single": means(values[1]), "multi": means(values[2]),
                  "group_counts": {"single": int(values[1][-1]), "multi": int(values[2][-1])}}
        return (result, records) if return_rows else result
    finally:
        model.train(was_training)


def contact_sheets(rows, directory, prefix, columns, cell=192, per_page=10):
    """Small labelled pages keep all reviewed rows visible without giant panels."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    font_path = Path("/data/CalliGen_czy/fonts/LXGWWenKai-Regular.ttf")
    font = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default()
    panels = []
    for page, start in enumerate(range(0, len(rows), per_page)):
        selected = rows[start:start + per_page]
        sheet = Image.new("RGB", (cell * len(columns), 24 + len(selected) * (cell + 24)), "white")
        draw = ImageDraw.Draw(sheet)
        for column, title in enumerate(columns):
            draw.text((column * cell + 3, 2), title, fill="black", font=font)
        for i, (label, images) in enumerate(selected):
            y = 24 + i * (cell + 24)
            draw.text((3, y), label, fill="black", font=font)
            for column, image in enumerate(images):
                sheet.paste(image.convert("RGB").resize((cell, cell)), (column * cell, y + 24))
        path = directory / f"{prefix}_{page:02d}.png"
        sheet.save(path)
        panels.append({"path": str(path), "sha256": file_sha256(path)})
    return panels


def foreground_distances(prediction, references):
    """Compare styles on a common foreground mask, not the mostly white background."""
    p = np.asarray(prediction.convert("L"), dtype=np.float32) / 255.
    refs = [np.asarray(reference.convert("L"), dtype=np.float32) / 255. for reference in references]
    mask = (p < .5) | np.logical_or.reduce([r < .5 for r in refs])
    if not mask.any():
        return [0.] * len(refs)
    return [float(np.abs(p - r)[mask].mean()) for r in refs]


def relative_quality(student, teacher):
    return {"l1_ratio": student["l1"] / max(teacher["l1"], 1e-12),
            "ssim_drop": teacher["ssim"] - student["ssim"],
            "ink_iou_drop": teacher["ink_iou"] - student["ink_iou"],
            "geometry_f1_drop": teacher["geometry_f1"] - student["geometry_f1"]}


def retention_pass(relative):
    return bool(relative["l1_ratio"] <= 1.05 and relative["ssim_drop"] <= .005
                and relative["ink_iou_drop"] <= .02 and relative["geometry_f1_drop"] <= .01)


@torch.inference_mode()
def compare_probes(model, config, device, reference, output_dir, batch_size=2):
    """Same condition/noise, three choices. Reference images are teacher outputs."""
    output_dir = Path(output_dir)
    records, panels = [], []
    confusion = np.zeros((3, 3), dtype=np.int64)
    tied = 0
    by_key = {(r["source_style"], r["name"], r["target_style"]): r for r in reference["cross_probe"]["records"]}
    split = reference["split"]
    for source_style in STYLES:
        dataset = StylePairs(config, source_style, split)
        indices = fixed_probes(dataset)
        sheet_rows = []
        for start in range(0, len(indices), batch_size):
            items = [dataset[i] for i in indices[start:start + batch_size]]
            conditions = torch.stack([x["condition"] for x in items]).to(device)
            names = [f"{source_style}:{x['name']}" for x in items]
            generated = {style: sample_model(model, conditions, config, style, names, f"cross:{split}") for style in STYLES}
            geometry = {style: hard_geometry_f1(generated[style], conditions) for style in STYLES}
            for j, item in enumerate(items):
                refs = []
                for style in STYLES:
                    entry = by_key[(source_style, item["name"], style)]
                    if file_sha256(entry["path"]) != entry["sha256"]:
                        raise ValueError("Teacher probe cache changed")
                    with Image.open(entry["path"]) as image:
                        refs.append(image.copy())
                images = [image_from_tensor(item["condition"])]
                for target_index, style in enumerate(STYLES):
                    image = image_from_tensor(generated[style][j])
                    distances = foreground_distances(image, refs)
                    minimum = min(distances)
                    is_tied = sum(abs(d - minimum) < 1e-8 for d in distances) > 1
                    winner = int(np.argmin(distances))
                    if is_tied:
                        tied += 1
                    else:
                        confusion[target_index, winner] += 1
                    records.append({"source_style": source_style, "target_style": style, "name": item["name"],
                                    "text": item["text"], "teacher_foreground_l1": dict(zip(STYLES, distances)),
                                    "nearest_teacher": None if is_tied else STYLES[winner], "tie": is_tied,
                                    "geometry_f1": geometry[style][j]})
                    images.append(image)
                sheet_rows.append((item["text"], images))
        panels.extend(contact_sheets(sheet_rows, output_dir, source_style, ("input", *STYLES)))
    return {"count": len(records), "records": records, "confusion": confusion.tolist(), "ties": tied,
            "style_order": list(STYLES), "panels": panels,
            "note": "Nearest-teacher foreground distance is a diagnostic, not an independent font classifier.",
            "visual_review_pending": True}


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    from experiment.EXP04.common import load_config, save_json
    from experiment.EXP04.audit import ensure_test_reference
    from calligen.inference import ModelRunner
    config = load_config(args.config)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    checkpoint = Path(config["data_root"]) / args.arm / "checkpoints/best.pt"
    log = Path(config["log_dir"]) / args.arm
    log.mkdir(parents=True, exist_ok=True)
    output_dir = log / "results"
    output_dir.mkdir(exist_ok=True)
    baseline = json.loads((Path(config["log_dir"]) / "teacher_baseline.json").read_text())
    test_reference = ensure_test_reference(config, device, args.batch_size)
    runner = ModelRunner(checkpoint, device=str(device))
    if runner.model_type != "cfm_pixel_unet_multistyle":
        raise ValueError("Expected a multistyle student checkpoint")
    started = time.monotonic()
    report = {"arm": args.arm, "checkpoint": str(checkpoint), "checkpoint_sha256": runner.sha256,
              "step": runner.step, "sampling": config["sampling"], "styles": {},
              "teacher_baseline_sha256": file_sha256(Path(config["log_dir"]) / "teacher_baseline.json")}
    for style in STYLES:
        result = {}
        for split in ("val", "test"):
            result[split], rows = evaluate_model(runner.model, config, style, split, device,
                                                batch_size=args.batch_size, return_rows=True)
            write_csv(log / f"{style}_{split}_metrics.csv", rows)
        teacher = test_reference["teachers"][style]["test"]["metrics"]
        result["teacher_test"] = teacher
        result["retention"] = relative_quality(result["test"]["metrics"], teacher)
        result["retention_pass"] = retention_pass(result["retention"])
        val_teacher = baseline["teachers"][style]["val"]["metrics"]
        result["val_retention"] = relative_quality(result["val"]["metrics"], val_teacher)
        m = result["test"]["metrics"]
        result["absolute_quality_pass"] = bool(m["l1"] <= .02 and m["ssim"] >= .95 and m["ink_iou"] >= .85
                                               and m["l1"] < min(m["white_l1"], m["skeleton_l1"]))
        report["styles"][style] = result
        save_json(log / "evaluation.json", report)
    report["cross_probe"] = compare_probes(runner.model, config, device, test_reference, output_dir / "cross", args.batch_size)
    names = ("永", "水", "恒", "月", "日", "书法", "牡丹", "不认识", "甜咸之争", "没人在乎你")
    sketches, report["examples"] = [], []
    for name in names:
        with Image.open(REPO / "inference_skeleton" / f"{name}.jpg") as opened:
            image = opened.copy()
        images = [image]
        for style in STYLES:
            generated = runner.generate(image, style=style)
            path = output_dir / f"{name}_{style}.png"
            generated.save(path)
            images.append(generated)
            report["examples"].append({"name": name, "style": style, "path": str(path), "sha256": file_sha256(path)})
        sketches.append((name, images))
    report["handdrawn_panels"] = contact_sheets(sketches, output_dir, "handdrawn", ("input", *STYLES), cell=256)
    report["latency_seconds"] = {}
    with Image.open(REPO / "inference_skeleton/永.jpg") as opened:
        image = opened.copy()
    for style in STYLES:
        runner.generate(image, style=style)
        times = []
        for _ in range(10):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            runner.generate(image, style=style)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - tick)
        report["latency_seconds"][style] = {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)), "requests": 10}
    report.update(seconds=time.monotonic() - started, checkpoint_bytes=checkpoint.stat().st_size,
                  parameter_count=sum(p.numel() for p in runner.model.parameters()),
                  retention_pass=all(v["retention_pass"] for v in report["styles"].values()),
                  absolute_quality_pass=all(v["absolute_quality_pass"] for v in report["styles"].values()),
                  visual_review_pending=True,
                  latency_scope="preprocessing+Euler32+PIL; excludes HTTP")
    if device.type == "cuda":
        report["resident_gpu_gib"] = torch.cuda.memory_allocated(device) / 1024 ** 3
        report["peak_gpu_gib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    save_json(log / "evaluation.json", report)
    print(json.dumps({"arm": args.arm, "retention_pass": report["retention_pass"],
                      "absolute_quality_pass": report["absolute_quality_pass"], "visual_review_pending": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--arm", required=True, choices=("joint", "offline", "mopd"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    main(parser.parse_args())
