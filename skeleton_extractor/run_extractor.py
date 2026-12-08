import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from prepare_data import read_jsonl, save_png, write_jsonl

WIDTHS = (32, 64, 128, 256)
THRESHOLD = 0.5
SEED = 42


class CenterlineUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(
            self.block(a, b) for a, b in zip((1, *WIDTHS[:-1]), WIDTHS)
        )
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(a, b, 2, 2)
            for a, b in zip(reversed(WIDTHS[1:]), reversed(WIDTHS[:-1]))
        )
        self.decoder = nn.ModuleList(self.block(2 * c, c) for c in reversed(WIDTHS[:-1]))
        self.output = nn.Conv2d(WIDTHS[0], 1, 1)

    @staticmethod
    def block(in_width, out_width):
        return nn.Sequential(
            nn.Conv2d(in_width, out_width, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_width),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_width, out_width, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_width),
            nn.SiLU(inplace=True),
        )

    def forward(self, image):
        skips = []
        x = image
        for layer in self.encoder[:-1]:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoder[-1](x)
        for upsample, decoder, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = decoder(torch.cat((upsample(x), skip), dim=1))
        return self.output(x)


class Images(Dataset):
    def __init__(self, root, rows, image_key, paired):
        self.root = root
        self.rows = rows
        self.image_key = image_key
        self.paired = paired

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.read(row[self.image_key])
        label = self.read(row["heatmap"]) if self.paired else row["sample_id"]
        return image, label

    def read(self, path):
        image = cv2.imread(str(self.root / path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (256, 256):
            raise ValueError(f"Invalid dataset image: {path}")
        return torch.from_numpy(image[None])


def batches(root, rows, image_key, paired, count, workers, shuffle, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Images(root, rows, image_key, paired), batch_size=count, num_workers=workers,
        pin_memory=True, shuffle=shuffle, drop_last=False, generator=generator,
        persistent_workers=workers > 0, prefetch_factor=2 if workers else None,
    )


def input_tensor(images):
    return 1 - images.to("cuda", non_blocking=True, dtype=torch.float32, memory_format=torch.channels_last) / 255


def target_tensor(labels):
    return labels.to("cuda", non_blocking=True, dtype=torch.float32, memory_format=torch.channels_last) / 255


def objective(logits, target):
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum((1, 2, 3)) + 1) / ((probability + target).sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


@torch.inference_mode()
def score(model, loader):
    model.eval()
    total = torch.zeros(5, dtype=torch.float64, device="cuda")
    samples = 0
    for image, label in loader:
        x = input_tensor(image)
        target = target_tensor(label)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        pred = (logits.sigmoid() >= THRESHOLD).to(torch.float32)
        true = (target >= 0.95).to(torch.float32)
        nearby_true = F.max_pool2d(true, 5, stride=1, padding=2)
        nearby_pred = F.max_pool2d(pred, 5, stride=1, padding=2)
        total += torch.stack((
            objective(logits, target) * len(image),
            (pred * nearby_true).sum(), pred.sum(), (true * nearby_pred).sum(), true.sum(),
        )).to(torch.float64)
        samples += len(image)
    loss, hit_pred, pred_n, hit_target, target_n = total.tolist()
    precision = hit_pred / max(pred_n, 1)
    recall = hit_target / max(target_n, 1)
    return {
        "samples": samples, "loss": loss / samples,
        "precision_at_2px": precision, "recall_at_2px": recall,
        "f1_at_2px": 2 * precision * recall / max(precision + recall, 1e-9),
    }


def state_dict_cpu(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def save_torch(file, state):
    temporary = file.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(file)


def save_json(file, obj):
    temporary = file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


def model_on_gpu():
    return CenterlineUNet().to(device="cuda", memory_format=torch.channels_last)


def train(args):
    root = args.root
    rows = read_jsonl(root / "extractor/pairs.jsonl")
    splits = {split: [row for row in rows if row["split"] == split] for split in ("train", "val", "test")}
    if not all(splits.values()):
        raise ValueError("Extractor supervision is missing one or more splits")
    args.run.mkdir(parents=True, exist_ok=True)
    model = model_on_gpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, fused=True)
    validation = batches(root, splits["val"], "image", True, args.batch, 4, False)
    best = args.run / "best.pt"
    last = args.run / "last.pt"
    history = []
    best_f1 = -1.0
    start = 1
    if last.is_file():
        resume = torch.load(last, map_location="cpu", weights_only=True)
        if resume["epochs"] != args.epochs:
            raise ValueError("Resume the same epoch schedule for this run")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        history = resume["history"]
        best_f1 = max(row["validation"]["f1_at_2px"] for row in history)
        start = resume["epoch"] + 1
    param_count = sum(p.numel() for p in model.parameters())
    print("TRAIN", torch.cuda.get_device_name(), "parameters", param_count, "batch", args.batch,
          "epochs", args.epochs, "split counts", {key:len(value) for key, value in splits.items()}, flush=True)
    for epoch in range(start, args.epochs + 1):
        loader = batches(root, splits["train"], "image", True, args.batch, args.workers, True, SEED + epoch)
        model.train()
        cumulative = torch.tensor(0.0, device="cuda")
        seen = 0
        step_started = time.monotonic()
        total_steps = args.epochs * len(loader)
        for step, (image, label) in enumerate(loader, 1):
            tick = (epoch - 1) * len(loader) + step
            warmup = min(1.0, tick / 140)
            cosine = 0.5 + 0.5 * math.cos(math.pi * tick / total_steps)
            optimizer.param_groups[0]["lr"] = warmup * (0.0001 + cosine * 0.0009)
            x = input_tensor(image)
            y = target_tensor(label)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            loss = objective(logits, y)
            loss.backward()
            optimizer.step()
            seen += len(image)
            cumulative += loss.detach() * len(image)
            if step == 10 or step % 80 == 0:
                average = cumulative.item() / seen
                if not math.isfinite(average):
                    raise FloatingPointError(f"Nonfinite objective at epoch {epoch} step {step}")
                print(f"EPOCH {epoch}/{args.epochs} STEP {step}/{len(loader)} "
                      f"loss={average:.4f} elapsed_s={time.monotonic()-step_started:.1f} "
                      f"gpu_peak_GiB={torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True)
        validation_result = score(model, validation)
        summary = {
            "epoch": epoch, "train_loss": cumulative.item() / seen,
            "elapsed_seconds": time.monotonic() - step_started, "validation": validation_result,
        }
        history.append(summary)
        print("EPOCH_END", json.dumps(summary), flush=True)
        checkpoint = {"epoch": epoch, "model": state_dict_cpu(model), "architecture": "CenterlineUNet",
                      "widths": list(WIDTHS), "validation": validation_result}
        if validation_result["f1_at_2px"] > best_f1:
            best_f1 = validation_result["f1_at_2px"]
            save_torch(best, checkpoint)
        save_torch(last, {**checkpoint, "optimizer": optimizer.state_dict(), "epochs": args.epochs, "history": history})
        save_json(args.run / "history.json", history)
        del loader

    selected = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model"])
    test = score(model, batches(root, splits["test"], "image", True, args.batch, 4, False))
    result = {
        "parameter_count": param_count, "epoch": selected["epoch"], "training_epochs": args.epochs,
        "selected_val": selected["validation"], "synthetic_test": test, "threshold": THRESHOLD,
    }
    save_json(args.run / "metrics.json", result)
    print("TRAIN_COMPLETE", json.dumps(result), flush=True)


@torch.inference_mode()
def write_predictions(model, loader, directory, count):
    seen = set()
    for image, identifiers in loader:
        x = input_tensor(image)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heatmaps = model(x).float().sigmoid()
        heatmaps = (heatmaps * 255).round().to(torch.uint8).squeeze(1).cpu().numpy()
        for identifier, heatmap in zip(identifiers, heatmaps):
            if identifier in seen or heatmap.max() < 32:
                raise ValueError(f"Duplicate/stale/empty pseudo-label: {identifier}")
            seen.add(identifier)
            save_png(directory / f"{identifier}.png", heatmap)
        if len(seen) % 1024 == 0 or len(seen) == count:
            print("PREDICTED", len(seen), "/", count, flush=True)
    if len(seen) != count:
        raise ValueError("Extractor output count disagrees with index")


def predict(args):
    root = args.root
    source = args.run / "best.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model = model_on_gpu()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with source.open("rb") as handle:
        sha256 = hashlib.sha256(handle.read()).hexdigest()
    descriptor = f"{source}:{sha256[:16]}"
    fonts = root / "font_pairs"
    rows = read_jsonl(fonts / "glyphs.jsonl")
    hcsu = root / "review/hcsu_tie"
    review_rows = read_jsonl(hcsu / "annotations.jsonl")
    if any(p.exists() for p in (fonts / "pairs.jsonl", fonts / "skeletons", hcsu / "predictions")):
        raise FileExistsError("An extractor output is already present")

    with tempfile.TemporaryDirectory(prefix=".predict-", dir=root) as scratch:
        stage = Path(scratch)
        font_pred = stage / "skeletons"
        review_pred = stage / "predictions"
        font_pred.mkdir()
        review_pred.mkdir()
        write_predictions(model, batches(root, rows, "glyph", False, args.batch, args.workers, False), font_pred, len(rows))
        write_predictions(model, batches(root, review_rows, "image", False, args.batch, 4, False), review_pred, len(review_rows))
        results = [{
            **row, "skeleton": f"font_pairs/skeletons/{row['sample_id']}.png",
            "label_source": "extractor_prediction", "extractor_checkpoint": descriptor,
        } for row in rows]
        write_jsonl(stage / "pairs.jsonl", results)
        save_json(stage / "prediction_manifest.json", {
            "checkpoint": str(source), "sha256": sha256, "created_utc": datetime.now(timezone.utc).isoformat(),
            "count": len(review_rows), "format": "8-bit PNG heatmap, 255 = strongest centerline response",
            "images": {row["sample_id"]: row["image"] for row in review_rows},
        })
        font_pred.rename(fonts / "skeletons")
        review_pred.rename(hcsu / "predictions")
        (stage / "prediction_manifest.json").rename(hcsu / "prediction_manifest.json")
        (stage / "pairs.jsonl").rename(fonts / "pairs.jsonl")
    print("FONT_PAIRS_READY", len(results), dict(Counter(row["split"] for row in results)), flush=True)
    print("HCSU_PREDICTIONS_READY", len(review_rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "predict"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 4
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA device supporting BF16")
    (train if args.action == "train" else predict)(args)
