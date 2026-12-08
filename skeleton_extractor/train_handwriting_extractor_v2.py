import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from prepare_data import read_jsonl, stable_seed
from run_extractor import (
    WIDTHS, SEED, Images, batches, input_tensor, model_on_gpu,
    objective as bce_dice, save_json, save_torch, state_dict_cpu, target_tensor,
)

GROUPS = ("regular", "connected", "strongly_connected")
THRESHOLDS = (0.35, 0.5, 0.65)
LOSS_NAMES = ("weighted_mae", "bce_dice")
SPLIT_SIZES = {"train": 97800, "val": 2898, "test": 7236}


def weighted_mae(logits, target):
    absolute_error = (logits.sigmoid() - target).abs()
    foreground = target >= 0.10
    dims = (1, 2, 3)
    near_line = (absolute_error * foreground).sum(dims) / foreground.sum(dims).clamp_min(1)
    background = (absolute_error * ~foreground).sum(dims) / (~foreground).sum(dims).clamp_min(1)
    return 0.5 * (near_line + background).mean()


LOSSES = {"weighted_mae": weighted_mae, "bce_dice": bce_dice}


class EvaluationImages(Images):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, GROUPS.index(self.rows[index]["handwriting_group"])


def evaluation_loader(root, rows, batch, workers=4):
    return DataLoader(
        EvaluationImages(root, rows, "image", True), batch_size=batch,
        num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
    )


def counts_at_radius(pred, true, radius):
    kernel = 2 * radius + 1
    near_truth = F.max_pool2d(true, kernel, 1, radius)
    near_prediction = F.max_pool2d(pred, kernel, 1, radius)
    return torch.stack((
        (pred * near_truth).sum((2, 3)),
        pred.sum((2, 3)),
        (true * near_prediction).sum((2, 3)),
        true.sum((2, 3)).expand(-1, pred.shape[1]),
    ), dim=-1)


def scores(counts):
    hit_prediction, predicted, hit_target, target = counts
    precision = hit_prediction / max(predicted, 1)
    recall = hit_target / max(target, 1)
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


@torch.inference_mode()
def evaluate(model, loader, thresholds):
    model.eval()
    thresholds_gpu = torch.tensor(thresholds, device="cuda")[None, :, None, None]
    totals = torch.zeros((len(GROUPS), len(thresholds), 2, 4), device="cuda", dtype=torch.float64)
    for image, heatmap, group in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_tensor(image))
        pred = (logits.float().sigmoid() >= thresholds_gpu).float()
        true = (target_tensor(heatmap) >= 0.95).float()
        per_sample = torch.stack([counts_at_radius(pred, true, radius) for radius in (1, 2)], dim=-2)
        totals.index_add_(0, group.to("cuda", non_blocking=True), per_sample.double())
    totals = totals.cpu().tolist()
    results = []
    for index, threshold in enumerate(thresholds):
        by_group = {}
        for j, group in enumerate(GROUPS):
            by_group[group] = {f"at_{radius}px": scores(totals[j][index][radius - 1]) for radius in (1, 2)}
        result = {"threshold": threshold, "by_group": by_group, "samples": len(loader.dataset)}
        for radius in (1, 2):
            for key in ("f1", "precision", "recall"):
                result[f"macro_{key}_at_{radius}px"] = sum(
                    by_group[group][f"at_{radius}px"][key] for group in GROUPS
                ) / len(GROUPS)
        results.append(result)
    return results


def rank(result):
    return result["macro_f1_at_1px"], result["macro_precision_at_1px"], -abs(result["threshold"] - 0.5)


def report(run, stage, **details):
    status = {"stage": stage, "updated_at_unix": time.time(), **details}
    save_json(run / "progress.json", status)
    print("PROGRESS", json.dumps(status, ensure_ascii=False), flush=True)


def initialize_model():
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    return model_on_gpu()


def optimize(model, optimizer, image, heatmap, loss):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_tensor(image)).float()
    value = loss(logits, target_tensor(heatmap))
    value.backward()
    optimizer.step()
    return value.detach()


def smoke(root, rows, run, workers):
    path = run / "smoke.json"
    if path.exists():
        return
    slots = defaultdict(list)
    for row in rows:
        slots[row["handwriting_group"], row["appearance"], row.get("augmentation", {}).get("type")].append(row)
    rng = random.Random(SEED)
    for values in slots.values():
        rng.shuffle(values)
    small = []
    while len(small) < 128:
        for group in slots.values():
            if group:
                small.append(group.pop())
            if len(small) == 128:
                break
    report(run, "smoke", step=0, steps=100, samples=len(small))
    loader = batches(root, small, "image", True, 32, min(workers, 4), True)
    validation = evaluation_loader(root, small, 32, workers=2)
    model = initialize_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    before = evaluate(model, validation, (0.5,))[0]
    stream = iter(loader)
    model.train()
    for step in range(1, 101):
        try:
            image, heatmap = next(stream)
        except StopIteration:
            stream = iter(loader)
            image, heatmap = next(stream)
        loss = optimize(model, optimizer, image, heatmap, weighted_mae)
        if step in (1, 25, 50, 100):
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite smoke loss at step {step}")
            report(run, "smoke", steps=100, step=step, loss=value)
    after = evaluate(model, validation, (0.5,))[0]
    before_f1, after_f1 = before["macro_f1_at_1px"], after["macro_f1_at_1px"]
    if after_f1 < 0.70 or after_f1 < before_f1 + 0.2:
        raise RuntimeError(f"Smoke overfit did not pass: F1@1px {before_f1:.3f} to {after_f1:.3f}")
    save_json(path, {"before": before, "after": after, "steps": 100, "samples": len(small)})
    print("SMOKE_PASSED", before_f1, after_f1, flush=True)


def train_stage(args, training, validation, stage, loss_name, epochs):
    folder = args.run / stage
    folder.mkdir(exist_ok=True)
    loss_fn = LOSSES[loss_name]
    history = []
    last = folder / "last.pt"
    best = folder / "best.pt"
    config = {"stage": stage, "loss_name": loss_name, "epochs": epochs, "batch": args.batch}
    model = initialize_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    if last.exists():
        previous = torch.load(last, map_location="cpu", weights_only=True)
        if previous["config"] != config:
            raise ValueError(f"Resume configuration mismatch in {folder}")
        history = previous["history"]
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        del previous

    best_rank = max((rank(row["validation"]) for row in history), default=(-1, -1, -1))
    steps_per_epoch = math.ceil(len(training) / args.batch)
    for epoch in range(len(history) + 1, epochs + 1):
        loader = batches(args.root, training, "image", True, args.batch, args.workers, True, SEED + epoch)
        model.train()
        start = time.monotonic()
        accumulated = torch.zeros((), device="cuda")
        seen = 0
        report(args.run, stage, epoch=epoch, epochs=epochs, step=0, steps_per_epoch=steps_per_epoch)
        for step, (image, heatmap) in enumerate(loader, 1):
            tick = (epoch - 1) * steps_per_epoch + step
            cosine = 0.5 + 0.5 * math.cos(math.pi * tick / (epochs * steps_per_epoch))
            optimizer.param_groups[0]["lr"] = min(1.0, tick / 140) * (1e-4 + 9e-4 * cosine)
            loss = optimize(model, optimizer, image, heatmap, loss_fn)
            accumulated += loss * len(image)
            seen += len(image)
            if step == 10 or step % 80 == 0 or step == steps_per_epoch:
                average = accumulated.item() / seen
                if not math.isfinite(average):
                    raise FloatingPointError(f"Nonfinite {loss_name} objective at {stage}/{epoch}/{step}")
                report(args.run, stage, epoch=epoch, epochs=epochs, step=step,
                       steps_per_epoch=steps_per_epoch, loss=average,
                       elapsed_s=round(time.monotonic() - start, 2),
                       gpu_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))

        validation_results = evaluate(model, validation, THRESHOLDS)
        selected = max(validation_results, key=rank)
        history.append({"epoch": epoch, "loss": accumulated.item() / seen,
                        "duration_s": round(time.monotonic() - start, 2),
                        "validation": selected, "threshold_results": validation_results})
        checkpoint = {"epoch": epoch, "model": state_dict_cpu(model), "architecture": "CenterlineUNet",
                      "widths": list(WIDTHS), "validation": selected, "config": config,
                      "threshold": selected["threshold"]}
        if rank(selected) > best_rank:
            save_torch(best, checkpoint)
            best_rank = rank(selected)
        save_torch(last, {**checkpoint, "optimizer": optimizer.state_dict(), "history": history})
        save_json(folder / "history.json", history)
        report(args.run, stage, epoch=epoch, epochs=epochs, step=steps_per_epoch,
               steps_per_epoch=steps_per_epoch, validated=True,
               f1_at_1px=selected["macro_f1_at_1px"], epoch_seconds=history[-1]["duration_s"])
        del loader

    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    return {"checkpoint": str(best), "epoch": checkpoint["epoch"], "validation": checkpoint["validation"]}


def overlay(image, predicted, target=None):
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if target is not None:
        color[target] = (178, 143, 24)
    color[predicted] = (35, 65, 215)
    return color


@torch.inference_mode()
def review(model, args, val, threshold):
    from handwriting_augment_v2 import wild_image

    folder = args.run / "review"
    folder.mkdir(exist_ok=True)
    validation_paths = [row for row in read_jsonl(args.root / "paths.jsonl") if row["split"] == "val"]
    randomizer = random.Random(SEED)
    selected = [row for group in GROUPS for row in randomizer.sample(
        [row for row in validation_paths if row["handwriting_group"] == group], 3
    )]
    by_path = {row["path_id"]: row for row in val if row["appearance"] == "thick_pointed"}
    greys, targets, metadata = [], [], []
    for row in selected:
        match = by_path[row["path_id"]]
        target = cv2.imread(str(args.root / match["centerline"]), cv2.IMREAD_GRAYSCALE) == 0
        thick = cv2.imread(str(args.root / match["image"]), cv2.IMREAD_GRAYSCALE)
        wild, _ = wild_image(row["strokes_xy"], stable_seed(f"review/{row['path_id']}"))
        for image, label in ((thick, "thick_pointed"), (wild, "oscillating_width")):
            greys.append(image)
            targets.append(target)
            metadata.append({"id": f"{row['path_id']}_{label}", "character": row["character"],
                             "kind": label, "handwriting_group": row["handwriting_group"]})

    annotation = args.root.parent / "review/hcsu_tie/annotations.jsonl"
    if annotation.is_file():
        train_chars = {row["character"] for row in read_jsonl(args.root / "paths.jsonl") if row["split"] == "train"}
        for style in ("行书", "草书"):
            choices = [row for row in read_jsonl(annotation)
                       if row["script_style"] == style and row["character"] not in train_chars
                       and (args.root.parent / row["image"]).is_file()]
            for row in randomizer.sample(choices, min(6, len(choices))):
                image = cv2.imread(str(args.root.parent / row["image"]), cv2.IMREAD_GRAYSCALE)
                if image is not None and image.shape == (256, 256):
                    greys.append(image)
                    targets.append(None)
                    metadata.append({"id": row["sample_id"], "character": row["character"],
                                     "kind": style, "calligrapher": row["calligrapher"]})
    inputs = input_tensor(torch.from_numpy(np.stack(greys)[:, None]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = (model(inputs).float().sigmoid() >= threshold).cpu().numpy()[:, 0]
    for row, image, pred, target in zip(metadata, greys, predictions, targets):
        result = np.concatenate([cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), overlay(image, pred, target)], axis=1)
        filename = f"{row['id']}.png"
        if not cv2.imwrite(str(folder / filename), result):
            raise OSError(f"Could not write review image {filename}")
        row["file"] = filename
    save_json(folder / "samples.json", metadata)
    return len(metadata)


def main(args):
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = args.run / "progress.json"
        if (args.run / "metrics.json").exists():
            print("TRAINING ALREADY COMPLETE", args.run, flush=True)
            return
        try:
            job(args)
        except BaseException as error:
            stage = json.loads(progress.read_text())["stage"] if progress.exists() else "startup"
            report(args.run, "failed", failed_stage=stage, error=str(error))
            raise


def job(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA GPU required")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 4
    pairs = args.root / "extractor/pairs.jsonl"
    digest = hashlib.sha256(pairs.read_bytes()).hexdigest()
    config = {"dataset": str(args.root), "pairs_sha256": digest, "gpu": torch.cuda.get_device_name(),
              "batch": args.batch, "pilot_epochs_per_loss": 3, "formal_epochs": 12, "seed": SEED}
    config_file = args.run / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError("Run configuration changed")
    save_json(config_file, config)
    splits = defaultdict(list)
    for row in read_jsonl(pairs):
        splits[row["split"]].append(row)
    if {name: len(split) for name, split in splits.items()} != SPLIT_SIZES:
        raise ValueError("Unexpected dataset split sizes")
    smoke(args.root, splits["train"], args.run, args.workers)
    validation = evaluation_loader(args.root, splits["val"], args.batch)
    pilots = {
        name: train_stage(args, splits["train"], validation, f"pilot_{name}", name, 3)
        for name in LOSS_NAMES
    }
    winner = max(LOSS_NAMES, key=lambda name: rank(pilots[name]["validation"]))
    save_json(args.run / "selection.json", {"winner": winner, "pilots": pilots})
    report(args.run, "loss_selected", loss=winner)
    best = train_stage(args, splits["train"], validation, "formal", winner, 12)
    report(args.run, "final_test", loss=winner, best_epoch=best["epoch"])
    model = initialize_model()
    model.load_state_dict(torch.load(best["checkpoint"], map_location="cpu", weights_only=True)["model"])
    threshold = best["validation"]["threshold"]
    test = evaluate(model, evaluation_loader(args.root, splits["test"], args.batch), (threshold,))[0]
    result = {"loss": winner, "threshold": threshold, "best": best, "test": test, "pilots": pilots,
              "parameter_count": sum(p.numel() for p in model.parameters())}
    try:
        result["review_images"] = review(model, args, splits["val"], threshold)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        result["review_error"] = str(error)
        print("REVIEW ERROR", repr(error), flush=True)
    save_json(args.run / "metrics.json", result)
    report(args.run, "complete", loss=winner, test_f1_at_1px=test["macro_f1_at_1px"],
           best_checkpoint=best["checkpoint"])


def self_test():
    truth = torch.zeros(1, 1, 7, 7)
    truth[0, 0, 3, 3] = 1
    pred = torch.zeros(1, 3, 7, 7)
    pred[0, 0, 3, 3] = pred[0, 1, 4, 4] = pred[0, 2, 5, 3] = 1
    assert [scores(c)["f1"] for c in counts_at_radius(pred, truth, 1)[0].tolist()] == [1, 1, 0]
    assert [scores(c)["f1"] for c in counts_at_radius(pred, truth, 2)[0].tolist()] == [1, 1, 1]
    logits = torch.zeros_like(truth, requires_grad=True)
    loss = weighted_mae(logits, truth)
    assert loss.item() == 0.5
    loss.backward()
    assert logits.grad[0, 0, 3, 3] < 0 < logits.grad[0, 0, 3, 2]
    print("CPU loss and metric self-check passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.root is None or args.run is None:
            parser.error("--root and --run are required")
        main(args)

