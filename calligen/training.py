"""Single-node DDP Pix2Pix training with one best-only inference artifact."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .checkpoints import BestCheckpoint
from .data import PairedFontDataset, DistributedEvalSampler
from .imaging import PREPROCESS
from .models import ResnetGenerator, PatchDiscriminator

STYLE = {"id": "wenkai", "name": "霞鹜文楷", "description": "文楷笔画风格，由配对骨架数据训练生成。"}


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def unwrap(model):
    return model.module if isinstance(model, DDP) else model


def autocast(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


@torch.inference_mode()
def validate(generator, loader, device, precision, limit=0):
    generator.eval()
    totals = torch.zeros(5, dtype=torch.float64, device=device)
    for index, batch in enumerate(loader):
        if limit and index >= limit:
            break
        a = batch["A"].to(device, non_blocking=True)
        b = batch["B"].to(device, non_blocking=True)
        with autocast(device, precision):
            predicted = generator(a)
        output, target, source = (x.float().clamp(-1, 1).add(1).div(2) for x in (predicted, b, a))
        l1 = (output - target).abs().flatten(1).mean(1)
        ink_out, ink_target = output.mean(1) < .5, target.mean(1) < .5
        intersection = (ink_out & ink_target).flatten(1).sum(1)
        union = (ink_out | ink_target).flatten(1).sum(1).clamp_min(1)
        totals[0] += l1.sum()
        totals[1] += (intersection / union).sum()
        totals[2] += (1 - target).flatten(1).mean(1).sum()
        totals[3] += (source - target).abs().flatten(1).mean(1).sum()
        totals[4] += b.shape[0]
    if dist.is_initialized():
        dist.all_reduce(totals)
    if totals[4].item() == 0:
        raise ValueError("Validation dataset is empty")
    result = (totals[:4] / totals[4]).tolist()
    generator.train()
    return dict(zip(("val_l1", "val_ink_iou", "white_l1", "skeleton_l1"), result))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path)
    parser.add_argument("--real_dir", type=Path)
    parser.add_argument("--sk_dir", type=Path)
    parser.add_argument("--out_dir", type=Path, default=Path("/data/CalliGen_czy"))
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8, help="Batch per GPU")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=.5)
    parser.add_argument("--max_steps", type=int, default=100000)
    parser.add_argument("--max_seconds", type=float, default=10800)
    parser.add_argument("--lambda_l1", type=float, default=100.)
    parser.add_argument("--lambda_lpips", type=float, default=.8)
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--amp", action="store_true", help="Legacy alias; mixed precision is enabled by default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--n_blocks", type=int, default=9)
    parser.add_argument("--log_freq", type=int, default=25)
    parser.add_argument("--eval_batches", type=int, default=0, help="0 evaluates the complete validation split")
    parser.add_argument("--patience", type=int, default=8, help="Epochs without improvement; 0 disables early stopping")
    parser.add_argument("--no-save", action="store_true", help="Smoke tests do not create any model files")
    parser.add_argument("--init", type=Path, help="Warm start G only; not optimizer-state resumption")
    # Accept original invocations without restoring their historical checkpoint/sample outputs.
    parser.add_argument("--ckpt_freq", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--sample_freq", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--inference_dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.data_dir and not (args.real_dir and args.sk_dir):
        parser.error("Supply --data_dir or both --real_dir and --sk_dir")
    if min(args.batch, args.max_steps, args.log_freq, args.img_size) < 1 or args.max_seconds <= 0:
        parser.error("Batch, steps, log frequency, size and time limit must be positive")
    if args.img_size % 4:
        parser.error("--img_size must be divisible by 4")
    return args


def train(args):
    existing_best = args.out_dir / "checkpoints/best.pt"
    if existing_best.is_file() and not args.no_save:
        if args.init is None or args.init.resolve() != existing_best.resolve():
            raise FileExistsError(f"Preserving {existing_best}. To warm start, pass --init {existing_best}")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if world > 2:
        raise ValueError("This machine profile permits at most two GPUs")
    if world > 1 and not torch.cuda.is_available():
        raise RuntimeError("DDP training requires CUDA")
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested BF16 is not supported; use --precision fp16")
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=device)
    torch.set_num_threads(4)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    logs_dir = args.out_dir / "logs"
    if rank == 0:
        logs_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    log_path = logs_dir / ("smoke.jsonl" if args.no_save else "train.jsonl")

    def log(event, **values):
        if rank == 0:
            record = {"event": event, **values}
            print(json.dumps(record, ensure_ascii=False), flush=True)
            with log_path.open("a") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    kwargs = dict(real_dir=args.real_dir, sk_dir=args.sk_dir, data_dir=args.data_dir,
                  img_size=args.img_size, seed=args.seed)
    dataset = PairedFontDataset(**kwargs, split="train", augment=True)
    validation = PairedFontDataset(**kwargs, split="val")
    if len(dataset) < args.batch * world:
        raise ValueError("Dataset is smaller than the global batch size")
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed) if world > 1 else None
    loader_args = dict(batch_size=args.batch, num_workers=args.num_workers,
                       pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
                       persistent_workers=args.num_workers > 0)
    if args.num_workers:
        loader_args["prefetch_factor"] = 2
    loader = DataLoader(dataset, sampler=sampler, shuffle=sampler is None, drop_last=True, **loader_args)
    val_loader = DataLoader(validation, sampler=DistributedEvalSampler(validation, rank, world), **loader_args)
    model_config = dict(in_channels=3, out_channels=3, ngf=args.ngf, n_blocks=args.n_blocks)
    generator = ResnetGenerator(**model_config).to(device)
    discriminator = PatchDiscriminator(ndf=args.ndf).to(device)

    def initialize(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(module.weight, 0., .02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    generator.apply(initialize)
    discriminator.apply(initialize)
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if checkpoint.get("model_config", model_config) != model_config:
            raise ValueError("Warm-start model architecture differs")
        generator.load_state_dict(checkpoint["G"])
    if world > 1:
        generator = DDP(generator, device_ids=[local_rank], broadcast_buffers=False)
        discriminator = DDP(discriminator, device_ids=[local_rank], broadcast_buffers=False)
    raw_g, raw_d = unwrap(generator), unwrap(discriminator)
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, .999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, .999))
    use_scaler = device.type == "cuda" and args.precision == "fp16"
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)
    perceptual = None
    if not args.no_lpips:
        import lpips
        perceptual = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    mse = nn.MSELoss()
    saver = BestCheckpoint(args.out_dir / "checkpoints/best.pt")
    started = time.monotonic()
    log("start", world_size=world, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        train_pairs=len(dataset), val_pairs=len(validation), batch_per_gpu=args.batch,
        model_config=model_config, precision=args.precision, max_seconds=args.max_seconds,
        saving="disabled" if args.no_save else "best_generator_only", seed=args.seed)
    initial = validate(raw_g, val_loader, device, args.precision, args.eval_batches)
    if not math.isfinite(initial["val_l1"]):
        raise FloatingPointError("Non-finite initial validation metric")
    log("initial_validation", **initial)
    step, epoch, no_improvement = 0, 0, 0
    best_metric = initial["val_l1"] if args.init else math.inf
    saver.best = best_metric
    last_log_time, last_log_step = time.monotonic(), 0
    stopped = False
    while step < args.max_steps and not stopped:
        if sampler is not None:
            sampler.set_epoch(epoch)
        generator.train()
        discriminator.train()
        for batch in loader:
            a, b = (batch[key].to(device, non_blocking=True) for key in ("A", "B"))
            fraction = max(step / args.max_steps, (time.monotonic() - started) / args.max_seconds)
            lr = args.lr * max(.1, min(1., 2 * (1 - fraction)))
            for optimizer in (opt_g, opt_d):
                for group in optimizer.param_groups:
                    group["lr"] = lr
            # D step: inference through unwrapped G avoids an unmatched DDP forward.
            opt_d.zero_grad(set_to_none=True)
            raw_d.requires_grad_(True)
            with torch.no_grad(), autocast(device, args.precision):
                fake = raw_g(a)
            with autocast(device, args.precision):
                real_score = discriminator(torch.cat((a, b), 1))
                fake_score = discriminator(torch.cat((a, fake.detach()), 1))
                loss_d = .5 * (mse(real_score, torch.ones_like(real_score)) + mse(fake_score, torch.zeros_like(fake_score)))
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            # G step: frozen unwrapped D still propagates gradients to generated pixels.
            opt_g.zero_grad(set_to_none=True)
            raw_d.requires_grad_(False)
            with autocast(device, args.precision):
                fake = generator(a)
                score = raw_d(torch.cat((a, fake), 1))
                loss_gan = mse(score, torch.ones_like(score))
                loss_l1 = (fake.float() - b.float()).abs().mean()
                loss_g = loss_gan + args.lambda_l1 * loss_l1
                if perceptual is not None:
                    # LPIPS accepts the existing [-1,1] tensors directly.
                    loss_g = loss_g + args.lambda_lpips * perceptual(fake.float(), b.float()).mean()
            finite = torch.tensor(int(torch.isfinite(loss_g).item() and torch.isfinite(loss_d).item()), device=device)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()
            raw_d.requires_grad_(True)
            step += 1
            if step % args.log_freq == 0 or step == 1:
                now = time.monotonic()
                log("train", step=step, epoch=epoch + 1, seconds=round(now - started, 2),
                    loss_d=loss_d.item(), loss_g=loss_g.item(), loss_l1=loss_l1.item(), lr=lr,
                    images_per_second=round((step - last_log_step) * args.batch * world / (now - last_log_time), 2),
                    peak_memory_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else 0)
                last_log_time, last_log_step = now, step
            stop_flag = torch.tensor(int(step >= args.max_steps or time.monotonic() - started >= args.max_seconds), device=device)
            if world > 1:
                dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            if stop_flag.item():
                stopped = True
                break
        epoch += 1
        metrics = validate(raw_g, val_loader, device, args.precision, args.eval_batches)
        if not math.isfinite(metrics["val_l1"]):
            raise FloatingPointError("Non-finite validation metric")
        improved = metrics["val_l1"] < best_metric
        no_improvement = 0 if improved else no_improvement + 1
        if improved:
            best_metric = metrics["val_l1"]
            if rank == 0 and not args.no_save:
                saver.update(best_metric, raw_g, model_config=model_config,
                             preprocess={**PREPROCESS, "size": args.img_size}, step=step, style=STYLE)
        log("validation", step=step, epoch=epoch, seconds=round(time.monotonic() - started, 2),
            improved=improved, **metrics)
        if args.patience and no_improvement >= args.patience:
            stopped = True
    summary = {"step": step, "epochs": epoch, "seconds": round(time.monotonic() - started, 2),
               "best_val_l1": best_metric, "initial_validation": initial,
               "checkpoint": str(saver.path) if not args.no_save else None}
    log("finished", **summary)
    if rank == 0 and not args.no_save:
        (logs_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if dist.is_initialized():
        dist.destroy_process_group()
    return summary


def main():
    try:
        train(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
