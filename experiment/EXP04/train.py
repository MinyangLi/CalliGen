#!/usr/bin/env python3
"""One EXP04 phase per torchrun process: warmup, joint, offline, or MOPD."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiment.EXP04.common import (PHASES, checkpoint_path, load_config, now,
    save_json, sha256, source_hashes, stop_requested, verify_teachers)
from experiment.EXP04.training import (STYLES, BalancedBatches, RoutedPairs,
    assert_finite, autocast, generator, initialize_student, kd_weight,
    learning_rate, new_ema, probability_path, rollout_states, selection_key,
    stratified_indices, update_ema, velocity_mse)


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def save_checkpoint(path, model, c, arm, run_id, step, key, metrics, initial_hash, provenance):
    from calligen.multistyle import MODEL_TYPE, STYLE_TO_INDEX
    from experiment.EXP01.fm import PREPROCESS
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    payload = {
        "format_version": 3, "model_type": MODEL_TYPE, "ema": True,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": c["model"], "sampling": c["sampling"], "preprocess": PREPROCESS,
        "styles": [{k: c["styles"][s][k] for k in ("id", "name", "description")} for s in STYLES],
        "style_to_index": STYLE_TO_INDEX, "default_style": "wenkai",
        "experiment": c["experiment"], "arm": arm, "run_id": run_id, "step": step,
        "metric": {"name": "worst_relative_val_l1", "value": key[0], "mean_ratio": key[1]},
        "validation": metrics, "initial_parameter_sha256": initial_hash,
        "teacher_sha256": {s: c["styles"][s]["checkpoint_sha256"] for s in STYLES},
        "character_sha256": c["character_sha256"], "reference": c["reference"],
        **provenance,
    }
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train(args):
    from calligen.multistyle import build_model, velocity
    from experiment.EXP01.fm import build_model as build_teacher, velocity as teacher_velocity
    from experiment.EXP04.data import StylePairs
    from experiment.EXP04.evaluate import evaluate_model

    c = load_config(args.config)
    settings = c["training"]
    expected_world = len(c["gpus"])
    if args.batch_per_gpu is not None:
        settings["batch_per_gpu"] = args.batch_per_gpu
        settings["gradient_accumulation"] = settings["per_style_batch"] // (expected_world * args.batch_per_gpu)
    rank, local_rank = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if (world != expected_world or torch.cuda.device_count() != expected_world
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(map(str, c["gpus"]))):
        raise RuntimeError(f"EXP04 requires torchrun with physical GPUs {c['gpus']} and world size {expected_world}")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("EXP04 requires BF16-capable GPUs")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    run_id = os.environ.get("EXP04_RUN_ID", "manual")
    phase = "preflight" if args.preflight else "train"
    no_save = args.preflight or args.no_save
    log_dir = Path(c["log_dir"]) / args.arm
    path = checkpoint_path(c, args.arm)
    if rank == 0:
        verify_teachers(c)
        log_dir.mkdir(parents=True, exist_ok=True)
        if path.exists() and not no_save:
            raise FileExistsError(f"Preserving existing EXP04 checkpoint: {path}")
    dist.barrier()

    def log(event, **values):
        if rank == 0:
            record = {"timestamp": now(), "run_id": run_id, "arm": args.arm,
                      "phase": phase, "event": event, **values}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            with (log_dir / f"{phase}.jsonl").open("a") as stream:
                stream.write(line + "\n")
            save_json(log_dir / "status.json", record)

    random.seed(c["seed"] + rank)
    np.random.seed(c["seed"] + rank)
    torch.manual_seed(c["seed"])
    warmup_path = checkpoint_path(c, "warmup")
    warm_start = args.arm != "warmup" and warmup_path.exists()
    if args.arm != "warmup" and not warm_start and not args.preflight:
        raise FileNotFoundError("Run the common warmup before the three experimental arms")
    initial_path = warmup_path if warm_start else Path(c["styles"]["wenkai"]["checkpoint"])
    raw = initialize_student(c["model"], initial_path, build_model, warm_start=warm_start)
    initial_hash = parameter_hash(raw)
    raw = raw.to(device)
    ema = new_ema(raw)
    model = DDP(raw, device_ids=[local_rank], broadcast_buffers=False)
    use_kd = args.arm in ("offline", "mopd")
    teachers, teacher_hashes = {}, {}
    if use_kd:
        for style in STYLES:
            payload = torch.load(c["styles"][style]["checkpoint"], map_location="cpu", weights_only=True)
            expected_config = {k: v for k, v in c["model"].items() if k != "num_class_embeds"}
            if payload["model_config"] != expected_config:
                raise ValueError(f"Teacher architecture differs for {style}")
            teacher = build_teacher(payload["model_config"])
            teacher.load_state_dict(payload["model"], strict=True)
            teacher_hashes[style] = parameter_hash(teacher)
            teachers[style] = teacher.to(device).eval().requires_grad_(False)
            del payload
    datasets = [StylePairs(c, style, "train", augment=False) for style in STYLES]
    steps = c["preflight_steps"] if args.preflight else settings["warmup_steps" if args.arm == "warmup" else "arm_steps"]
    batch_sampler = BalancedBatches([len(d) for d in datasets], seed=c["seed"], steps=steps,
        rank=rank, world=world, microbatch=settings["batch_per_gpu"],
        per_style_batch=settings["per_style_batch"], distill=use_kd)
    accumulation = settings["gradient_accumulation"]
    if batch_sampler.accumulation != accumulation:
        raise ValueError("Gradient accumulation does not preserve global batch24")
    loader_kwargs = {"num_workers": settings["workers_per_gpu"], "pin_memory": True,
                     "worker_init_fn": seed_worker, "generator": generator(c["seed"], "loader", rank)}
    if settings["workers_per_gpu"]:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(RoutedPairs(datasets), batch_sampler=batch_sampler, **loader_kwargs)
    batches = iter(loader)
    optimizer = torch.optim.AdamW(raw.parameters(), lr=settings["learning_rate"],
        betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"])
    best_key, best_step = (float("inf"), float("inf")), None
    validation_steps, last_validation = [], None
    train_seconds = validation_seconds = 0.
    started = time.monotonic()
    baseline_path = Path(c["log_dir"]) / "teacher_baseline.json"
    provenance = {
        "initial_checkpoint": str(initial_path), "initial_checkpoint_sha256": sha256(initial_path),
        "manifest_sha256": {s: sha256(Path(c["styles"][s]["dataset_root"]) / "manifest.json") for s in STYLES},
        "teacher_baseline_sha256": sha256(baseline_path) if baseline_path.is_file() else None,
    }
    teacher_l1 = None
    if not args.preflight:
        from experiment.EXP04.audit import validate_reference
        baseline = validate_reference(c, json.loads(baseline_path.read_text()), "val")
        teacher_l1 = {s: baseline["teachers"][s]["val"]["metrics"]["l1"] for s in STYLES}
        selection_key(teacher_l1, teacher_l1)
    save_json(log_dir / f"{phase}_rank{rank}.json", {"pid": os.getpid(), "rank": rank,
        "run_id": run_id, "physical_gpu": c["gpus"][local_rank],
        "initial_parameter_sha256": initial_hash,
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid)})
    if rank == 0:
        save_json(log_dir / f"{phase}_config.json", {"config": c, "run_id": run_id,
            **provenance, "initial_parameter_sha256": initial_hash, "sources_sha256": source_hashes()})

    def validate(step):
        nonlocal best_key, best_step, validation_seconds, last_validation
        tick = time.monotonic()
        results = {s: evaluate_model(ema, c, s, "val", device, multistyle=True,
            batch_size=settings["batch_per_gpu"], rank=rank, world=world) for s in STYLES}
        key = selection_key({s: results[s]["metrics"]["l1"] for s in STYLES}, teacher_l1)
        improved = key < best_key
        if improved:
            best_key, best_step = key, step
            if rank == 0 and not no_save:
                save_checkpoint(path, ema, c, args.arm, run_id, step, key, results, initial_hash, provenance)
        elapsed = time.monotonic() - tick
        validation_seconds += elapsed
        validation_steps.append(step)
        last_validation = results
        log("validation", step=step, metrics=results, selection_key=list(key),
            best_step=best_step, saved=improved and not no_save, seconds=elapsed)
        dist.barrier()

    log("start", max_steps=steps, initialization=str(initial_path),
        world_size=world, physical_gpus=c["gpus"],
        initial_parameter_sha256=initial_hash, batch_per_gpu=settings["batch_per_gpu"],
        gradient_accumulation=accumulation, matched_global_batch=24,
        distillation_global_batch=24 if use_kd else 0, train_pairs=dict(zip(STYLES, map(len, datasets))),
        preflight_forces_full_kd=bool(args.preflight and use_kd), saving=not no_save)
    if not args.preflight:
        validate(0)
    totals = torch.zeros((3, 3), dtype=torch.float64, device=device)
    reason, completed_steps = "fixed_budget", 0
    for step in range(1, steps + 1):
        tick = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(step, steps, settings)
        for group in optimizer.param_groups:
            group["lr"] = lr
        weight = kd_weight(step, settings, preflight=args.preflight) if use_kd else 0.
        for style_id, style in enumerate(STYLES):
            for micro in range(accumulation):
                batch = next(batches)
                condition, target = [batch[k].to(device, non_blocking=True) for k in ("condition", "target")]
                rng = generator(c["seed"], "fm", step, style_id, micro, rank, device=device)
                noise = torch.randn(target.shape, device=device, generator=rng)
                times = torch.rand(len(target), device=device, generator=rng)
                state, expected = probability_path(target, noise, times)
                last_micro = style_id == 2 and micro == accumulation - 1
                sync = last_micro and not use_kd
                with nullcontext() if sync else model.no_sync():
                    with autocast(device):
                        prediction = velocity(model, state, times, condition, style_id, c["sampling"]["time_scale"])
                    fm = velocity_mse(prediction, expected)
                    assert_finite(fm, device, "FM loss")
                    (fm / (3 * accumulation)).backward()
                totals[style_id, 0] += fm.detach()
                del prediction, state, expected, fm
                kd_total = torch.zeros((), device=device)
                if use_kd:
                    source_batch = next(batches)
                    source_condition, source_target = [source_batch[k].to(device, non_blocking=True) for k in ("condition", "target")]
                    rng = generator(c["seed"], "kd_noise", step, style_id, micro, rank, device=device)
                    noise = torch.randn(source_target.shape, device=device, generator=rng)
                    indices = stratified_indices(c["sampling"]["steps"], settings["distill_states"],
                        rng=generator(c["seed"], "kd_times", step, style_id, micro, rank))
                    if args.arm == "mopd":
                        states = rollout_states(raw, source_condition, style_id, noise, indices,
                            velocity, steps=32, time_scale=c["sampling"]["time_scale"])
                    else:
                        # This target belongs to source q: it supplies off-policy
                        # states only, never a pixel target for desired style s.
                        states = [(1 - k / 32) * noise + (k / 32) * source_target for k in indices]
                    for j, (k, kd_state) in enumerate(zip(indices, states)):
                        times = torch.full((len(kd_state),), k / 32, device=device)
                        with torch.no_grad(), autocast(device):
                            expected = teacher_velocity(teachers[style], kd_state, times,
                                source_condition, c["sampling"]["time_scale"])
                        sync = last_micro and j == len(indices) - 1
                        with nullcontext() if sync else model.no_sync():
                            with autocast(device):
                                prediction = velocity(model, kd_state, times, source_condition,
                                    style_id, c["sampling"]["time_scale"])
                            kd = velocity_mse(prediction, expected)
                            assert_finite(kd, device, "distillation loss")
                            (kd * weight / (3 * accumulation * len(indices))).backward()
                        kd_total += kd.detach() / len(indices)
                        del prediction, expected, kd
                    del states, source_condition, source_target, kd_state
                totals[style_id, 1] += kd_total
                totals[style_id, 2] += 1
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), settings["gradient_clip"])
        assert_finite(norm, device, "gradient norm")
        optimizer.step()
        update_ema(ema, raw, settings["ema_decay"])
        if any(p.grad is not None for teacher in teachers.values() for p in teacher.parameters()):
            raise AssertionError("Frozen teacher received a gradient")
        torch.cuda.synchronize(device)
        train_seconds += time.monotonic() - tick
        completed_steps = step
        if step == 1 or step % settings["log_interval"] == 0 or step == steps:
            dist.all_reduce(totals)
            losses = {s: {"fm": float(totals[i, 0] / totals[i, 2]),
                          "kd": float(totals[i, 1] / totals[i, 2])} for i, s in enumerate(STYLES)}
            log("step", step=step, losses=losses, kd_weight=weight, learning_rate=lr,
                gradient_norm=float(norm), train_seconds=train_seconds,
                seconds_per_step=train_seconds / step,
                peak_gpu_gib=torch.cuda.max_memory_allocated(device) / 1024**3)
            totals.zero_()
        stop = torch.tensor(int(rank == 0 and stop_requested(c, run_id)), device=device)
        dist.broadcast(stop, src=0)
        if stop.item():
            reason = "user_requested_stop"
            log("user_stop", step=step)
            break
        if not args.preflight and (step % settings["validation_interval"] == 0 or step == steps):
            validate(step)
    unchanged = all(parameter_hash(teacher) == teacher_hashes[s] for s, teacher in teachers.items())
    flag = torch.tensor(int(unchanged), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not flag.item():
        raise AssertionError("Frozen teacher parameters changed")
    summary = {"run_id": run_id, "arm": args.arm, "phase": phase, "steps": completed_steps,
        "world_size": world, "physical_gpus": c["gpus"],
        "reason": reason, "initial_parameter_sha256": initial_hash,
        "initial_checkpoint": str(initial_path), "train_seconds": train_seconds,
        "validation_seconds": validation_seconds, "total_seconds": time.monotonic() - started,
        "training_gpu_hours": train_seconds * world / 3600,
        "validation_steps": validation_steps, "last_validation": last_validation,
        "best_step": best_step, "best_selection_key": list(best_key) if best_step is not None else None,
        "checkpoint": str(path) if not no_save and path.exists() else None,
        "teachers_unchanged_all_ranks": True, "batch_per_gpu": settings["batch_per_gpu"],
        "gradient_accumulation": accumulation,
        "image_model_evaluations": {
            "student_training": completed_steps * 24 * (5 if use_kd else 1),
            "teacher": completed_steps * 24 * 4 if use_kd else 0,
            "student_rollout": completed_steps * 24 * 32 if args.arm == "mopd" else 0},
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 1024**3}
    if rank == 0:
        save_json(log_dir / f"{phase}_summary.json", summary)
    log("complete", **{k: v for k, v in summary.items() if k not in ("run_id", "arm", "phase")})
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--arm", required=True, choices=PHASES)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--batch-per-gpu", type=int, choices=(1, 2))
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        train(args)
    except BaseException as error:
        c = load_config(args.config)
        phase = "preflight" if args.preflight else "train"
        save_json(Path(c["log_dir"]) / "failures" / f"{args.arm}_{phase}_rank{os.environ.get('RANK', '0')}.json",
            {"run_id": os.environ.get("EXP04_RUN_ID"), "timestamp": now(),
             "kind": "cuda_oom" if isinstance(error, torch.OutOfMemoryError) else type(error).__name__,
             "arm": args.arm, "phase": phase, "error": str(error), "batch_per_gpu": args.batch_per_gpu})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
