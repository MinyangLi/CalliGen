#!/usr/bin/env python3
"""Two-GPU conditional flow matching. Preflight never writes a checkpoint."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from fm import (HERE, REPO, BestOnly, EvalShard, FontPairs, autocast, build_model,
                check_manifest, image_metrics, learning_rate, load_config,
                probability_path, sample, sha256, update_ema, velocity, write_json)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


@torch.inference_mode()
def validate(model, loader, device, config):
    model.eval()
    keys = ("l1", "ssim", "ink_iou", "white_l1", "skeleton_l1")
    totals = torch.zeros(len(keys) + 1, dtype=torch.float64, device=device)
    for batch in loader:
        condition = batch["condition"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        output = sample(model, condition, steps=32, seed=config["sampling"]["seed"],
                        names=batch["name"], namespace="val", time_scale=config["sampling"]["time_scale"])
        values = image_metrics(output, target, condition)
        totals[:-1] += torch.tensor([sum(row[key] for row in values) for key in keys], device=device)
        totals[-1] += len(values)
    dist.all_reduce(totals)
    if int(totals[-1]) != len(loader.dataset):
        raise ValueError("Validation sharding lost or duplicated samples")
    metrics = dict(zip(keys, (totals[:-1] / totals[-1]).tolist()))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Non-finite validation metric")
    return metrics


def train(args):
    config = load_config(args.config)
    settings = config["training"]
    if args.batch_per_gpu is not None:
        settings["batch_per_gpu"] = args.batch_per_gpu
    if args.gradient_accumulation is not None:
        settings["gradient_accumulation"] = args.gradient_accumulation
    batch_size, accumulation = settings["batch_per_gpu"], settings["gradient_accumulation"]
    if batch_size < 1 or accumulation < 1 or batch_size * accumulation * 2 != settings["global_batch"]:
        raise ValueError("Effective global batch must remain 16")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if world != 2 or os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3":
        raise RuntimeError("Launch with run.sh: exactly physical GPUs 2,3 and two DDP workers are required")
    root = Path(config["data_root"])
    best_path = root / "checkpoints/best.pt"
    if best_path.exists() and not args.preflight:
        raise FileExistsError(f"Preserving existing weights: {best_path}; use a new experiment root")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if torch.cuda.device_count() != 2 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected two visible BF16-capable CUDA devices")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Fixed algorithm choice assists audit; exact cross-hardware bitwise equivalence is not promised.
    torch.backends.cudnn.benchmark = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=15), device_id=device)
    phase = "preflight" if args.preflight else "train"
    log_path = HERE / f"{phase}.jsonl"
    run_id = os.environ.get("EXP01_RUN_ID", "manual")
    started = time.monotonic()

    def log(event, **values):
        if rank == 0:
            record = {"timestamp": datetime.now(timezone.utc).isoformat(),
                      "run_id": run_id, "phase": phase, "event": event, **values}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            write_json(HERE / "status.json", record)

    if rank == 0:
        manifest = check_manifest(root / "data")
        audit = {"config": config, "manifest_sha256": sha256(root / "data/manifest.json"),
                 "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                              if d.metadata.get("Name")},
                 "sources_sha256": {str(p.relative_to(REPO)): sha256(p) for p in [*HERE.iterdir(), REPO / "calligen/inference.py", REPO / "web/server/app.py"]
                                    if p.suffix in (".py", ".sh", ".json") and p.name in
                                    ("config.json", "fm.py", "prepare.py", "train.py", "evaluate.py", "run.sh", "start.sh", "infer.py", "inference.py", "app.py")},
                 "physical_gpus": [2, 3], "run_id": run_id,
                 "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                 "gpu_info": subprocess.check_output(["nvidia-smi", "-i", "2,3", "--query-gpu=index,uuid,name,driver_version",
                                                       "--format=csv,noheader"], text=True)}
        write_json(HERE / f"{phase}_config.json", audit)
    dist.barrier()
    manifest_hash = sha256(root / "data/manifest.json")
    random.seed(config["seed"] + rank)
    np.random.seed(config["seed"] + rank)
    torch.manual_seed(config["seed"])
    raw = build_model(config["model"]).to(device)
    ema = deepcopy(raw).eval().requires_grad_(False)
    model = DDP(raw, device_ids=[local_rank], broadcast_buffers=False)
    # Model initialization is identical across ranks; noise streams are independent afterward.
    torch.manual_seed(config["seed"] + rank)
    dataset = FontPairs(root / "data", "train", augment=True)
    validation = FontPairs(root / "data", "val")
    sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=config["seed"], drop_last=True)
    loader_args = {"batch_size": batch_size, "num_workers": settings["workers_per_gpu"],
                   "pin_memory": True, "worker_init_fn": seed_worker,
                   "generator": torch.Generator().manual_seed(config["seed"] + rank)}
    if settings["workers_per_gpu"]:
        loader_args.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(dataset, sampler=sampler, drop_last=True, **loader_args)
    val_loader = DataLoader(validation, sampler=EvalShard(validation, rank, world), **loader_args)
    if not len(loader):
        raise ValueError("Empty training loader")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"])
    saver = BestOnly(best_path)
    max_steps = config["preflight_steps"] if args.preflight else settings["max_steps"]
    epoch = 0
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    log("start", physical_gpus=[2, 3], batch_per_gpu=batch_size, accumulation=accumulation,
        global_batch=settings["global_batch"], max_steps=max_steps, train_pairs=len(dataset),
        val_pairs=len(validation), parameters=sum(p.numel() for p in raw.parameters()),
        checkpoint=None if args.preflight else str(best_path), manifest_sha256=manifest_hash)
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    train_seconds, validation_seconds, validation_runs = 0., 0., 0
    last_metrics = None
    for step in range(1, max_steps + 1):
        tick = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step - 1, settings)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for micro in range(accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                iterator = iter(loader)
                batch = next(iterator)
            condition = batch["condition"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            noise = torch.randn_like(target)
            time_value = torch.rand(target.shape[0], device=device)
            state, target_velocity = probability_path(target, noise, time_value)
            context = model.no_sync() if micro < accumulation - 1 else nullcontext()
            with context:
                with autocast(device):
                    prediction = velocity(model, state, time_value, condition, config["sampling"]["time_scale"])
                squared_error = (prediction.float() - target_velocity).square()
                loss = squared_error.mean()
                finite = torch.tensor(int(torch.isfinite(loss)), device=device)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError("Non-finite FM loss on at least one rank")
                (loss / accumulation).backward()
            foreground = target < 0
            totals += torch.stack((loss.detach().double(), squared_error[foreground].detach().sum().double(),
                                   foreground.sum().double(), squared_error[~foreground].detach().sum().double(),
                                   (~foreground).sum().double(), torch.ones((), device=device).double()))
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
        finite = torch.tensor(int(torch.isfinite(gradient_norm)), device=device)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("Non-finite gradients")
        optimizer.step()
        update_ema(ema, raw, settings["ema_decay"])
        torch.cuda.synchronize(device)
        train_seconds += time.monotonic() - tick
        if step % settings["log_interval"] == 0 or step == max_steps:
            dist.all_reduce(totals)
            log("step", step=step, epoch=epoch, fm_mse=(totals[0] / totals[5]).item(),
                foreground_mse=(totals[1] / totals[2].clamp_min(1)).item(),
                background_mse=(totals[3] / totals[4].clamp_min(1)).item(),
                lr=lr, gradient_norm=gradient_norm.item(), train_seconds=train_seconds,
                seconds_per_step=train_seconds / step,
                peak_gpu_gib=torch.cuda.max_memory_allocated(device) / 1024 ** 3)
            totals.zero_()
        evaluate_now = step == max_steps or (not args.preflight and step % settings["validation_interval"] == 0)
        if evaluate_now:
            tick = time.monotonic()
            metrics = validate(ema, val_loader, device, config)
            torch.cuda.synchronize(device)
            elapsed = time.monotonic() - tick
            validation_seconds += elapsed
            validation_runs += 1
            last_metrics = metrics
            saved = False
            if rank == 0 and not args.preflight:
                saved = saver.update(metrics["l1"], ema, config=config, step=step, manifest_hash=manifest_hash)
            log("validation", step=step, count=len(validation), sampler="euler", sampling_steps=32,
                metrics=metrics, saved=saved, seconds=elapsed,
                best_val_l1=None if args.preflight else saver.best)
            dist.barrier()
    summary = {"run_id": run_id, "phase": phase, "steps": max_steps,
               "batch_per_gpu": batch_size, "gradient_accumulation": accumulation,
               "global_batch": settings["global_batch"], "train_seconds": train_seconds,
               "validation_seconds": validation_seconds, "total_seconds": time.monotonic() - started,
               "last_validation": last_metrics, "manifest_sha256": manifest_hash,
               "best_checkpoint": None if args.preflight else str(best_path),
               "best_val_l1": None if args.preflight else saver.best,
               "estimated_formal_hours": (train_seconds / max_steps * settings["max_steps"] +
                   validation_seconds / max(validation_runs, 1) * math.ceil(settings["max_steps"] / settings["validation_interval"])) / 3600}
    if rank == 0:
        if not args.preflight:
            summary["checkpoint_sha256"] = sha256(best_path)
        write_json(HERE / f"{phase}_summary.json", summary)
    log("complete", **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--batch-per-gpu", type=int)
    parser.add_argument("--gradient-accumulation", type=int)
    args = parser.parse_args()
    try:
        train(args)
    except BaseException as error:
        rank = os.environ.get("RANK", "0")
        phase = "preflight" if args.preflight else "train"
        write_json(HERE / "failures" / f"{phase}_rank{rank}.json", {
            "run_id": os.environ.get("EXP01_RUN_ID", "manual"), "phase": phase,
            "rank": rank, "batch_per_gpu": args.batch_per_gpu,
            "kind": "cuda_oom" if isinstance(error, torch.OutOfMemoryError) else type(error).__name__,
            "error": str(error), "timestamp": datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
