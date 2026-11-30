#!/usr/bin/env python3
"""Full held-out test, fixed sampling budgets, hand sketches and latency report."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from fm import (HERE, REPO, FontPairs, check_manifest, image_metrics, load_config,
                sample, sha256, write_json)

sys.path.insert(0, str(REPO))
from calligen.inference import ModelRunner


@torch.inference_mode()
def evaluate_split(runner, root, split, steps, seed, batch_size):
    dataset = FontPairs(root / "data", split)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
    values = []
    for batch in loader:
        condition = batch["condition"].to(runner.device)
        result = sample(runner.model, condition, names=batch["name"], namespace=split,
                        seed=seed, steps=steps, time_scale=runner.sampling["time_scale"])
        metrics = image_metrics(result, batch["target"], condition)
        values.extend({"name": name, **row} for name, row in zip(batch["name"], metrics))
    means = {key: float(np.mean([row[key] for row in values])) for key in values[0] if key != "name"}
    return {"count": len(dataset), "steps": steps, "metrics": means}, values


def loss_plot(cache_dir):
    source = HERE / "train.jsonl"
    if not source.is_file():
        return
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.fonttype"] = "none"
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    training = [r for r in records if r["event"] == "step"]
    validation = [r for r in records if r["event"] == "validation"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for key, label in (("fm_mse", "All pixels"), ("foreground_mse", "Foreground"),
                       ("background_mse", "Background")):
        points = [(r["step"], r[key]) for r in training if r.get(key, 0) > 0]
        if points:
            axes[0, 0].semilogy(*zip(*points), label=label, linewidth=1)
    axes[0, 0].set(title="Flow matching training loss", ylabel="Velocity MSE")
    if training:
        axes[0, 0].legend()
    if validation:
        steps = [r["step"] for r in validation]
        axes[0, 1].semilogy(steps, [r["metrics"]["l1"] for r in validation], marker=".", label="Generated image")
        for key, label, color in (("white_l1", "White baseline", "tab:orange"),
                                  ("skeleton_l1", "Skeleton baseline", "tab:green")):
            axes[0, 1].axhline(validation[0]["metrics"][key], linestyle="--", linewidth=1, label=label, color=color)
        axes[0, 1].legend()
        axes[1, 0].plot(steps, [r["metrics"]["ssim"] for r in validation], marker=".")
        axes[1, 1].plot(steps, [r["metrics"]["ink_iou"] for r in validation], marker=".")
    axes[0, 1].set(title="Validation image error (Euler 32)", ylabel="L1 on [0,1]")
    axes[1, 0].set(title="Validation SSIM", ylabel="SSIM", ylim=(0, 1))
    axes[1, 1].set(title="Validation foreground IoU", ylabel="IoU", ylim=(0, 1))
    for axis in axes.flat:
        axis.set_xlabel("Optimizer step")
        axis.grid(True, alpha=.25)
        axis.set_xlim(0, max((r.get("step", 0) for r in records), default=1) or 1)
    figure.savefig(HERE / "loss_curves.svg")
    figure.savefig(HERE / "loss_curves.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(4)
    root = Path(config["data_root"])
    check_manifest(root / "data")
    runner = ModelRunner(root / "checkpoints/best.pt", device=args.device)
    if runner.model_type != "cfm_pixel_unet":
        raise ValueError("Not an FM checkpoint")
    checkpoint = torch.load(runner.path, map_location="cpu", weights_only=True)
    if checkpoint["manifest_sha256"] != sha256(root / "data/manifest.json"):
        raise ValueError("Dataset changed since training")
    del checkpoint
    report = {"checkpoint": str(runner.path), "checkpoint_sha256": runner.sha256,
              "checkpoint_step": runner.step, "selection_metric": runner.metric,
              "manifest_sha256": sha256(root / "data/manifest.json"), "device": str(runner.device),
              "evaluation_source_sha256": sha256(Path(__file__))}
    start = time.monotonic()
    report["test"], values = evaluate_split(runner, root, "test", 32, config["sampling"]["seed"], args.batch)
    with (HERE / "test_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    write_json(HERE / "evaluation.json", report)
    report["sampling_comparison"] = []
    for steps in (8, 16, 32, 64):
        comparison, _ = evaluate_split(runner, root, "val", steps, config["sampling"]["seed"], args.batch)
        with Image.open(REPO / "inference_skeleton/永.jpg") as image:
            original = image.copy()
        runner.sampling = {**runner.sampling, "steps": steps}
        runner.generate(original)  # warmup excluded
        durations = []
        for _ in range(10):
            if runner.device.type == "cuda":
                torch.cuda.synchronize(runner.device)
            tick = time.perf_counter()
            runner.generate(original)
            if runner.device.type == "cuda":
                torch.cuda.synchronize(runner.device)
            durations.append(time.perf_counter() - tick)
        comparison["latency_seconds"] = {"p50": float(np.percentile(durations, 50)),
                                          "p95": float(np.percentile(durations, 95)), "requests": 10,
                                          "scope": "image preprocessing + sampling + PIL output; excludes HTTP"}
        report["sampling_comparison"].append(comparison)
        write_json(HERE / "evaluation.json", report)
    runner.sampling = {**runner.sampling, "steps": 32}
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    report["examples"] = []
    names = ("永", "水", "恒", "月", "日", "书法", "牡丹", "不认识", "甜咸之争", "没人在乎你")
    sheet = Image.new("RGB", (1024, 512 * len(names)), "white")
    for index, name in enumerate(names):
        with Image.open(REPO / "inference_skeleton" / f"{name}.jpg") as image:
            generated = runner.generate(image)
            preview = image.convert("RGB")
            preview.thumbnail((512, 512))
        path = output / f"{name}.png"
        generated.save(path)
        sheet.paste(preview, (0, index * 512))
        sheet.paste(generated, (512, index * 512))
        report["examples"].append({"name": name, "path": str(path), "sha256": sha256(path)})
    sheet.save(output / "comparison.png")
    metrics, targets = report["test"]["metrics"], config["quality_targets"]
    report["quality_targets"] = targets
    report["quality_pass"] = (metrics["l1"] <= targets["l1_max"] and metrics["ssim"] >= targets["ssim_min"]
                               and metrics["ink_iou"] >= targets["ink_iou_min"]
                               and metrics["l1"] < min(metrics["white_l1"], metrics["skeleton_l1"]))
    report["seconds"] = time.monotonic() - start
    write_json(HERE / "evaluation.json", report)
    loss_plot(root / "cache/matplotlib")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
