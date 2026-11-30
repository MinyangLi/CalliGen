#!/usr/bin/env python3
"""Evaluate the two selected EMA artifacts only after paired training has stopped."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from common import (ARMS, HERE, REPO, FontPairs, all_metrics, checkpoint_path,
                    load_config, sample, sha256, verify_sources, write_json)
from calligen.inference import ModelRunner


@torch.inference_mode()
def evaluate_split(runner, config, split, batch_size):
    dataset = FontPairs(config["dataset_root"], split)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
    values = []
    for batch in loader:
        condition = batch["condition"].to(runner.device)
        output = sample(runner.model, condition, names=batch["name"], namespace=split,
                        seed=config["sampling"]["seed"], steps=32,
                        time_scale=config["sampling"]["time_scale"])
        rows = all_metrics(output, batch["target"], condition)
        values.extend({"name": name, "text": text, **row}
                      for name, text, row in zip(batch["name"], batch["text"], rows))
    metric_keys = [k for k in values[0] if k not in ("name", "text")]
    def means(items):
        return {key: float(np.mean([row[key] for row in items])) for key in metric_keys}
    return {"count": len(values), "sampling_steps": 32, "metrics": means(values),
            "single": means([r for r in values if len(r["text"]) == 1]),
            "multi": means([r for r in values if len(r["text"]) > 1])}, values


def loss_plot(config):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(config["data_root"]) / "cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(s) for s in (HERE / "train.jsonl").read_text().splitlines() if s.strip()]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for arm in ARMS:
        training = [r for r in rows if r["event"] == "step"]
        validation = [r for r in rows if r["event"] in ("baseline", "validation") and r["arm"] == arm]
        axes[0, 0].plot([r["step"] for r in training], [r["arms"][arm]["fm_mse"] for r in training], label=arm)
        for axis, key in ((axes[0, 1], "l1"), (axes[1, 0], "geometry_f1"), (axes[1, 1], "ssim")):
            axis.plot([r["step"] for r in validation], [r["metrics"][key] for r in validation], marker="o", label=arm)
    for axis, title in zip(axes.flat, ("Flow matching MSE", "Validation L1 (Euler32)",
                                       "Independent skeleton F1 (+/-2px)", "Validation SSIM")):
        axis.set(title=title, xlabel="Paired optimizer step")
        axis.grid(alpha=.25)
        axis.legend()
    fig.savefig(HERE / "loss_curves.png", dpi=160)
    fig.savefig(HERE / "loss_curves.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "resolved_config.json")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(4)
    verify_sources(config)
    summary = json.loads((HERE / "train_summary.json").read_text())
    if len(set(summary["steps_per_arm"].values())) != 1:
        raise AssertionError("Arm budgets differ")
    report = {"run_id": summary["run_id"], "started_at": datetime.now(timezone.utc).isoformat(),
              "steps_per_arm": summary["steps_per_arm"], "reason": summary["reason"],
              "initial_sha256": config["initial_sha256"], "manifest_sha256": config["manifest_sha256"],
              "sampling": config["sampling"], "evaluation_source_sha256": sha256(Path(__file__)), "arms": {}}
    names = ("永", "水", "恒", "月", "日", "书法", "牡丹", "不认识", "甜咸之争", "没人在乎你")
    comparison = Image.new("RGB", (1536, len(names) * 512), "white")
    started = time.monotonic()
    for arm_index, arm in enumerate(ARMS):
        checkpoint = checkpoint_path(config, arm)
        expected = summary["checkpoints"][arm]
        if sha256(checkpoint) != expected["sha256"]:
            raise ValueError(f"Selected {arm} checkpoint changed")
        runner = ModelRunner(checkpoint, device="cuda:0")
        result = {"checkpoint": str(checkpoint), "checkpoint_sha256": runner.sha256,
                  "checkpoint_step": runner.step, "selection_metric": runner.metric}
        for split in ("val", "test"):
            result[split], values = evaluate_split(runner, config, split, config["training"]["batch_per_gpu"])
            if result[split]["count"] != {"val": 425, "test": 426}[split]:
                raise AssertionError("Final split coverage differs")
            with (HERE / f"{arm}_{split}_metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        if abs(result["val"]["metrics"]["l1"] - expected["best_val_l1"]) > 1e-4:
            raise AssertionError("Independent validation disagrees with selected model")
        output = HERE / "results" / arm
        output.mkdir(parents=True, exist_ok=True)
        result["examples"] = []
        for index, name in enumerate(names):
            with Image.open(REPO / "inference_skeleton" / f"{name}.jpg") as image:
                generated = runner.generate(image)
                comparison.paste(image.convert("RGB").resize((512, 512)), (0, index * 512))
            path = output / f"{name}.png"
            generated.save(path)
            comparison.paste(generated, ((arm_index + 1) * 512, index * 512))
            result["examples"].append({"name": name, "path": str(path), "sha256": sha256(path)})
        with Image.open(REPO / "inference_skeleton/永.jpg") as source:
            original = source.copy()
        runner.generate(original)
        durations = []
        for _ in range(10):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            runner.generate(original)
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - tick)
        result["latency_seconds"] = {"p50": float(np.percentile(durations, 50)),
              "p95": float(np.percentile(durations, 95)), "requests": 10, "scope": "preprocess+Euler32+PIL; excludes HTTP"}
        m, target = result["test"]["metrics"], config["quality_targets"]
        result["quality_pass"] = (m["l1"] <= target["l1_max"] and m["ssim"] >= target["ssim_min"]
            and m["ink_iou"] >= target["ink_iou_min"] and m["l1"] < min(m["white_l1"], m["skeleton_l1"]))
        report["arms"][arm] = result
        write_json(HERE / "evaluation.json", report)
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    comparison.save(HERE / "results/comparison.png")
    a, b = (report["arms"][arm]["test"]["metrics"] for arm in ARMS)
    report["test_delta_consistency_minus_control"] = {key: b[key] - a[key] for key in a}
    report["interpretation"] = "Equal training budgets and initialization; report measured changes without assuming benefit."
    report["seconds"] = time.monotonic() - started
    report["quality_pass"] = all(r["quality_pass"] for r in report["arms"].values())
    write_json(HERE / "evaluation.json", report)
    loss_plot(config)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
