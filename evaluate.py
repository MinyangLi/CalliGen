#!/usr/bin/env python3
"""Evaluate an actual checkpoint on the full held-out split; render final examples."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
import torch
from torch.utils.data import DataLoader

from calligen.data import PairedFontDataset
from calligen.imaging import skeleton_bitmap, white_grayscale
from calligen.inference import ModelRunner


def verify_manifest(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text())
    pools = {name: set(chars) for name, chars in manifest["characters"].items()}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not pools[first] & pools[second], f"Character leakage: {first}/{second}"
    for row in manifest["samples"]:
        assert set(row["text"]) <= pools[row["split"]]
        assert all((data_dir / row[key]).is_file() for key in ("source", "target"))
    return {name: sum(row["split"] == name for row in manifest["samples"]) for name in pools}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/CalliGen_czy"))
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--examples-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = args.ckpt or args.root / "checkpoints/best.pt"
    runner = ModelRunner(checkpoint, device=args.device)
    output_dir = args.root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(checkpoint), "checkpoint_step": runner.step,
               "selection_metric": runner.metric, "device": str(runner.device),
               "checkpoint_sha256": runner.sha256}
    started = time.monotonic()
    if not args.examples_only:
        data_dir = args.root / "data"
        summary["split_counts"] = verify_manifest(data_dir)
        dataset = PairedFontDataset(data_dir=data_dir, split=args.split, img_size=runner.size)
        loader = DataLoader(dataset, batch_size=args.batch, num_workers=2)
        values = []
        for batch in loader:
            generated = runner.predict_tensor(batch["A"]).cpu().numpy()
            inputs = batch["A"].numpy()
            targets = batch["B"].numpy()
            for predicted, source, target in zip(generated, inputs, targets):
                predicted, source, target = [(array.clip(-1, 1) + 1) / 2 for array in (predicted, source, target)]
                gray_out, gray_target = predicted.mean(0), target.mean(0)
                ink_out, ink_target = gray_out < .5, gray_target < .5
                union = np.count_nonzero(ink_out | ink_target)
                values.append({"l1": float(np.abs(predicted - target).mean()),
                               "ssim": float(structural_similarity(gray_out, gray_target, data_range=1.)),
                               "ink_iou": float(np.count_nonzero(ink_out & ink_target) / max(union, 1)),
                               "white_l1": float((1 - target).mean()),
                               "skeleton_l1": float(np.abs(source - target).mean())})
        summary["split"], summary["count"] = args.split, len(values)
        summary["metrics"] = {key: float(np.mean([row[key] for row in values])) for key in values[0]}
        assert np.isfinite(list(summary["metrics"].values())).all()
        assert summary["metrics"]["l1"] < min(summary["metrics"]["white_l1"], summary["metrics"]["skeleton_l1"])
    repo = Path(__file__).resolve().parent
    font = ImageFont.truetype(str(args.root / "fonts/LXGWWenKai-Regular.ttf"), 26)
    examples, rows = [], []
    for name in ("永", "水", "书法"):
        with Image.open(repo / "inference_skeleton" / f"{name}.jpg") as image:
            input_image = white_grayscale(image, runner.size)
            generated = runner.generate(image)
        destination = output_dir / f"{name}.png"
        generated.save(destination)
        array = np.asarray(generated.convert("L"))
        ink_fraction = float((array < 128).mean())
        assert .001 < ink_fraction < .9, f"Invalid blank/dark output for {name}"
        examples.append({"name": name, "path": str(destination), "ink_fraction": ink_fraction,
                         "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
        rows.append((name, input_image, skeleton_bitmap(input_image, runner.size), generated))
    sheet = Image.new("RGB", (runner.size * 3, (runner.size + 48) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, original, skeleton, output) in enumerate(rows):
        y = i * (runner.size + 48)
        for j, (label, image) in enumerate(((f"{name} · 输入", original), ("模型输入骨架", skeleton), ("模型生成结果", output))):
            draw.text((j * runner.size + 16, y + 8), label, font=font, fill="black")
            sheet.paste(image.convert("RGB"), (j * runner.size, y + 48))
    sheet.save(output_dir / "comparison.png")
    summary["examples"], summary["seconds"] = examples, round(time.monotonic() - started, 2)
    logs = args.root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    report = logs / ("preview.json" if args.examples_only else "evaluation.json")
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
