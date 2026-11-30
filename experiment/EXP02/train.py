#!/usr/bin/env python3
"""Matched two-arm, two-GPU warm-start experiment; never changes EXP01 files."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from common import (ARMS, HERE, METRICS, REPO, BestOnly, EvalShard, FontPairs, Plateau,
    all_metrics, autocast, build_model, checkpoint_path, consistency_weight,
    learning_rate, load_config, load_extractor, probability_path, roundtrip_loss,
    sample, sha256, source_hashes, update_ema, velocity, verify_sources, write_json)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


@torch.inference_mode()
def validate(model, loader, device, config):
    model.eval()
    totals = torch.zeros(len(METRICS) + 1, dtype=torch.float64, device=device)
    for batch in loader:
        condition = batch["condition"].to(device, non_blocking=True)
        output = sample(model, condition, steps=32, seed=config["sampling"]["seed"],
                        names=batch["name"], namespace="val", time_scale=config["sampling"]["time_scale"])
        rows = all_metrics(output, batch["target"], condition)
        totals[:-1] += torch.tensor([sum(r[k] for r in rows) for k in METRICS], device=device)
        totals[-1] += len(rows)
    dist.all_reduce(totals)
    if int(totals[-1]) != 425:
        raise ValueError("Validation must cover all425 samples exactly once")
    values = totals[:-1] / totals[-1]
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite validation metric")
    return dict(zip(METRICS, values.tolist()))


def train(args):
    config = load_config(args.config)
    settings = config["training"]
    if args.batch_per_gpu is not None:
        settings["batch_per_gpu"] = args.batch_per_gpu
        settings["gradient_accumulation"] = 8 // args.batch_per_gpu
    batch_size, accumulation = settings["batch_per_gpu"], settings["gradient_accumulation"]
    if batch_size * accumulation * 2 != 16:
        raise ValueError("Global batch must stay16 per arm")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or os.environ.get("CUDA_VISIBLE_DEVICES") != "2,3":
        raise RuntimeError("EXP02 requires exactly physical GPUs2,3 and two ranks")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=15), device_id=device)
    phase = "preflight" if args.preflight else "train"
    run_id = os.environ["EXP02_RUN_ID"]
    started = time.monotonic()

    def log(event, **values):
        if rank == 0:
            row = {"timestamp": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
                   "phase": phase, "event": event, **values}
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            with (HERE / f"{phase}.jsonl").open("a") as stream:
                stream.write(line + "\n")
            write_json(HERE / "status.json", row)

    if rank == 0:
        verify_sources(config)
        if not args.preflight and any(checkpoint_path(config, arm).exists() for arm in ARMS):
            raise FileExistsError("EXP02 best checkpoints already exist; refusing overwrite on restart")
        write_json(HERE / f"{phase}_config.json", {"config": config, "run_id": run_id,
                   "sources_sha256": source_hashes(), "initial_sha256": config["initial_sha256"],
                   "manifest_sha256": config["manifest_sha256"], "physical_gpus": [2, 3]})
    write_json(HERE / f"{phase}_rank{rank}.json", {"pid": os.getpid(), "rank": rank,
               "run_id": run_id, "physical_gpu": (2, 3)[local_rank],
               "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid)})
    dist.barrier()
    random.seed(config["seed"] + rank)
    np.random.seed(config["seed"] + rank)
    torch.manual_seed(config["seed"])
    payload = torch.load(config["initial_checkpoint"], map_location="cpu", weights_only=True)
    if (payload["model_type"] != "cfm_pixel_unet" or not payload["ema"]
            or payload["model_config"] != config["model"]
            or payload["manifest_sha256"] != config["manifest_sha256"]):
        raise ValueError("Initialization architecture, EMA or dataset differs")
    initial_step = payload["step"]
    first = build_model(config["model"])
    first.load_state_dict(payload["model"])
    del payload
    first = first.to(device)
    raw = {"control": first, "consistency": deepcopy(first)}
    emas = {arm: deepcopy(net).eval().requires_grad_(False) for arm, net in raw.items()}
    models = {arm: DDP(net, device_ids=[local_rank], broadcast_buffers=False) for arm, net in raw.items()}
    optimizers = {arm: torch.optim.AdamW(net.parameters(), lr=settings["learning_rate"],
                  betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"])
                  for arm, net in raw.items()}
    extractor = load_extractor(config, device)
    extractor_reference = {key: value.detach().cpu().clone() for key, value in extractor.state_dict().items()}
    torch.manual_seed(config["seed"] + rank)
    dataset = FontPairs(config["dataset_root"], "train", augment=True)
    validation = FontPairs(config["dataset_root"], "val")
    sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=config["seed"], drop_last=True)
    loader_args = {"batch_size": batch_size, "num_workers": settings["workers_per_gpu"],
                   "pin_memory": True, "worker_init_fn": seed_worker,
                   "generator": torch.Generator().manual_seed(config["seed"] + rank)}
    if settings["workers_per_gpu"]:
        loader_args.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(dataset, sampler=sampler, drop_last=True, **loader_args)
    val_loader = DataLoader(validation, sampler=EvalShard(validation, rank, 2), **loader_args)
    savers = {arm: BestOnly(checkpoint_path(config, arm)) for arm in ARMS}
    best_steps = {arm: 0 for arm in ARMS}
    arm_configs = {arm: {**config, "experiment": config["experiment"] + "_" + arm} for arm in ARMS}
    trackers, last_metrics = {}, {}
    validation_seconds = 0.
    if not args.preflight:
        tick = time.monotonic()
        # Both EMA models are exact independent copies of the same loaded checkpoint.
        baseline = validate(emas["control"], val_loader, device, config)
        validation_seconds += time.monotonic() - tick
        for arm in ARMS:
            trackers[arm] = Plateau(baseline, config["early_stopping"])
            last_metrics[arm] = baseline
            if rank == 0:
                savers[arm].update(baseline["l1"], emas[arm], config=arm_configs[arm], step=0,
                                   manifest_hash=config["manifest_sha256"])
            log("baseline", arm=arm, step=0, count=425, metrics=baseline, sampling_steps=32)
        dist.barrier()
    max_steps = config["preflight_steps"] if args.preflight else settings["max_steps"]
    log("start", max_steps_per_arm=max_steps, initial_step=initial_step, batch_per_gpu=batch_size,
        accumulation=accumulation, global_batch_per_arm=16, train_pairs=len(dataset), val_pairs=425,
        shared_batch_noise_time=True, physical_gpus=[2, 3])
    epoch = 0
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    totals = torch.zeros((2, 5), dtype=torch.float64, device=device)
    train_seconds, reason = 0., "preflight" if args.preflight else "max_steps"
    validation_steps = []
    for step in range(1, max_steps + 1):
        tick = time.monotonic()
        paired_batches = []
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
            noise, times = torch.randn_like(target), torch.rand(len(target), device=device)
            state, expected = probability_path(target, noise, times)
            paired_batches.append((condition, state, expected, times))
        lr = learning_rate(step - 1, settings)
        norms = {}
        for arm_index, arm in enumerate(ARMS):
            model, optimizer = models[arm], optimizers[arm]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = lr
            for micro, (condition, state, expected, times) in enumerate(paired_batches):
                context = model.no_sync() if micro < accumulation - 1 else nullcontext()
                with context:
                    with autocast(device):
                        prediction = velocity(model, state, times, condition, config["sampling"]["time_scale"])
                    fm_loss = (prediction.float() - expected).square().mean()
                    if arm == "consistency":
                        cons_loss, eligible = roundtrip_loss(extractor, state, prediction, times, condition, config)
                        weight = consistency_weight(step, config)
                    else:
                        cons_loss, eligible, weight = prediction.float().sum() * 0., 0, 0.
                    loss = fm_loss + weight * cons_loss
                    finite = torch.tensor(int(torch.isfinite(loss)), device=device)
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if not finite.item():
                        raise FloatingPointError(f"Non-finite {arm} loss")
                    (loss / accumulation).backward()
                totals[arm_index] += torch.tensor([fm_loss.item(), cons_loss.item(), loss.item(),
                                                  eligible / len(times), 1.], device=device)
                del prediction, loss, fm_loss, cons_loss
            norm = torch.nn.utils.clip_grad_norm_(raw[arm].parameters(), settings["gradient_clip"])
            finite = torch.tensor(int(torch.isfinite(norm)), device=device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Non-finite {arm} gradient")
            optimizer.step()
            update_ema(emas[arm], raw[arm], settings["ema_decay"])
            norms[arm] = float(norm)
        if any(p.grad is not None for p in extractor.parameters()):
            raise AssertionError("Frozen extractor received parameter gradients")
        del paired_batches
        torch.cuda.synchronize(device)
        train_seconds += time.monotonic() - tick
        if step % settings["log_interval"] == 0 or step == max_steps:
            dist.all_reduce(totals)
            values = {arm: {"fm_mse": float(totals[i, 0] / totals[i, 4]),
                           "consistency_loss": float(totals[i, 1] / totals[i, 4]),
                           "total_loss": float(totals[i, 2] / totals[i, 4]),
                           "eligible_fraction": float(totals[i, 3] / totals[i, 4]),
                           "gradient_norm": norms[arm]} for i, arm in enumerate(ARMS)}
            log("step", step=step, epoch=epoch, arms=values, learning_rate=lr,
                consistency_weight=consistency_weight(step, config), train_seconds=train_seconds,
                seconds_per_paired_step=train_seconds / step,
                peak_gpu_gib=torch.cuda.max_memory_allocated(device) / 1024 ** 3)
            totals.zero_()
        if step == max_steps or (not args.preflight and step % settings["validation_interval"] == 0):
            stopped = {}
            for arm in ARMS:
                tick = time.monotonic()
                metrics = validate(emas[arm], val_loader, device, config)
                elapsed = time.monotonic() - tick
                validation_seconds += elapsed
                last_metrics[arm] = metrics
                saved = False
                if rank == 0 and not args.preflight:
                    saved = savers[arm].update(metrics["l1"], emas[arm], config=arm_configs[arm],
                                              step=step, manifest_hash=config["manifest_sha256"])
                    if saved:
                        best_steps[arm] = step
                if not args.preflight:
                    stopped[arm] = trackers[arm].update(metrics)
                log("validation", arm=arm, step=step, count=425, sampling_steps=32, metrics=metrics,
                    saved=saved, seconds=elapsed,
                    stale_validations=None if args.preflight else trackers[arm].stale)
                dist.barrier()
            validation_steps.append(step)
            if not args.preflight and all(stopped.values()):
                reason = "joint_plateau"
                log("early_stop", step=step, reason=reason,
                    stale_validations={arm: trackers[arm].stale for arm in ARMS})
                break
    unchanged = all(torch.equal(value.detach().cpu(), extractor_reference[key])
                    for key, value in extractor.state_dict().items())
    unchanged_rank = torch.tensor(int(unchanged), device=device)
    dist.all_reduce(unchanged_rank, op=dist.ReduceOp.MIN)
    if not unchanged_rank.item():
        raise AssertionError("Frozen extractor state changed")
    summary = {"run_id": run_id, "phase": phase, "steps_per_arm": {arm: step for arm in ARMS},
               "reason": reason, "initial_step": initial_step, "initial_sha256": config["initial_sha256"],
               "batch_per_gpu": batch_size, "gradient_accumulation": accumulation,
               "validation_steps": validation_steps, "last_validation": last_metrics,
               "train_seconds": train_seconds, "validation_seconds": validation_seconds,
               "total_seconds": time.monotonic() - started, "extractor_unchanged_all_ranks": True,
               "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3}
    if rank == 0:
        verify_sources(config)
        if not args.preflight:
            summary["checkpoints"] = {arm: {"path": str(checkpoint_path(config, arm)),
                "sha256": sha256(checkpoint_path(config, arm)), "best_step": best_steps[arm],
                "best_val_l1": savers[arm].best} for arm in ARMS}
        write_json(HERE / f"{phase}_summary.json", summary)
    log("complete", **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--batch-per-gpu", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    try:
        train(args)
    except BaseException as error:
        phase = "preflight" if args.preflight else "train"
        write_json(HERE / "failures" / f"{phase}_rank{os.environ.get('RANK', '0')}.json", {
            "run_id": os.environ.get("EXP02_RUN_ID"), "batch_per_gpu": args.batch_per_gpu,
            "kind": "cuda_oom" if isinstance(error, torch.OutOfMemoryError) else type(error).__name__,
            "error": str(error), "timestamp": datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
