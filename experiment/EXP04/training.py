"""Balanced, reproducible EXP04 losses and student-trajectory sampling.

The KD objective is velocity MSE. With the fixed Euler32 grid this is the
deterministic transition-MSE objective divided by the constant dt**2.
"""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import math

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

STYLES = ("wenkai", "xingshu", "caoshu")


def stream_seed(seed, *parts):
    value = ":".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63 - 1)


def generator(seed, *parts, device="cpu"):
    return torch.Generator(device=device).manual_seed(stream_seed(seed, *parts))


def stratified_indices(steps=32, count=4, *, rng=None):
    if count < 1 or steps % count:
        raise ValueError("Trajectory steps must divide into equal nonempty strata")
    width = steps // count
    return (torch.arange(count) * width + torch.randint(width, (count,), generator=rng)).tolist()


def source_style_ids(style, count=8, *, rng=None):
    """Exact global 4-own/2-other/2-other allocation, shuffled before sharding."""
    if style not in range(3) or count < 4 or count % 4:
        raise ValueError("Three styles and a per-style batch divisible by four are required")
    ids = [style] * (count // 2)
    for other in range(3):
        if other != style:
            ids.extend([other] * (count // 4))
    return torch.tensor(ids)[torch.randperm(count, generator=rng)].tolist()


class RoutedPairs(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(map(len, self.datasets))

    def __getitem__(self, key):
        style, index = key
        return self.datasets[style][index]


class BalancedBatches(Sampler):
    """One loader, two workers per rank; batches reproducible across all arms.

    Every round yields matched anchors and, for KD arms, source-font pairs.
    Desired style is controlled by the trainer, never inferred from source.
    """
    def __init__(self, lengths, *, seed, steps, rank, world=4, microbatch=2,
                 per_style_batch=8, distill=False):
        self.lengths = tuple(lengths)
        self.seed, self.steps, self.rank, self.world = seed, steps, rank, world
        self.microbatch, self.per_style_batch, self.distill = microbatch, per_style_batch, distill
        if len(lengths) != 3 or min(lengths) < per_style_batch:
            raise ValueError("Each style needs at least one full global style batch")
        if not 0 <= rank < world or per_style_batch % (world * microbatch):
            raise ValueError("Invalid rank or batch partition")
        self.accumulation = per_style_batch // (world * microbatch)

    def __len__(self):
        return self.steps * 3 * self.accumulation * (2 if self.distill else 1)

    def __iter__(self):
        for step in range(1, self.steps + 1):
            for style in range(3):
                g = generator(self.seed, "anchor_rows", step, style)
                anchor = [(style, i) for i in torch.randperm(self.lengths[style], generator=g)[:self.per_style_batch].tolist()]
                anchor = anchor[self.rank::self.world]
                source = []
                if self.distill:
                    g = generator(self.seed, "source_rows", step, style)
                    ids = source_style_ids(style, self.per_style_batch, rng=g)
                    pools = {q: iter(torch.randperm(self.lengths[q], generator=g).tolist()) for q in range(3)}
                    source = [(q, next(pools[q])) for q in ids][self.rank::self.world]
                for micro in range(self.accumulation):
                    start, end = micro * self.microbatch, (micro + 1) * self.microbatch
                    yield anchor[start:end]
                    if self.distill:
                        yield source[start:end]


def probability_path(target, noise, times):
    t = times.reshape(-1, *([1] * (target.ndim - 1)))
    return (1 - t) * noise + t * target, target - noise


def velocity_mse(student, teacher):
    """Teacher target is always detached, including in unit tests."""
    if student.shape != teacher.shape:
        raise ValueError("Student and teacher velocity shapes must match exactly")
    return (student.float() - teacher.detach().float()).square().mean()


def learning_rate(step, total_steps, settings):
    """One-based optimizer step; linear warmup followed by cosine decay."""
    warmup = settings["lr_warmup_steps"]
    high, low = settings["learning_rate"], settings["minimum_learning_rate"]
    if step <= warmup:
        return high * step / max(1, warmup)
    progress = min(1., (step - warmup) / max(1, total_steps - warmup))
    return low + (high - low) * .5 * (1 + math.cos(math.pi * progress))


def kd_weight(step, settings, *, preflight=False):
    if preflight:
        return float(settings["kd_weight"])
    ramp = settings["kd_ramp_steps"]
    fraction = min(1., max(0., (step - 1) / max(1, ramp - 1)))
    return float(settings["kd_weight"]) * fraction


def selection_key(student_l1, teacher_l1):
    if set(student_l1) != set(STYLES) or set(teacher_l1) != set(STYLES):
        raise ValueError("Selection requires all three styles")
    if any(not math.isfinite(v) or v <= 0 for v in teacher_l1.values()):
        raise ValueError("Teacher L1 baselines must be finite and positive")
    ratios = [student_l1[s] / teacher_l1[s] for s in STYLES]
    if any(not math.isfinite(v) or v < 0 for v in ratios):
        raise ValueError("Student L1 metrics must be finite and nonnegative")
    return max(ratios), sum(ratios) / 3


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


@torch.no_grad()
def rollout_states(model, condition, style_id, noise, indices, velocity,
                   *, steps=32, time_scale=1000.):
    """Fresh current-student trajectory; no clipping and no retained graph."""
    if len(set(indices)) != len(indices) or any(k < 0 or k >= steps for k in indices):
        raise ValueError("Selected states must be distinct Euler starting indices")
    was_training = model.training
    model.eval()
    state, saved = noise.detach().clone().float(), {}
    try:
        for k in range(steps):
            if k in indices:
                saved[k] = state.detach().clone()
            times = torch.full((len(state),), k / steps, device=state.device)
            with autocast(state.device):
                prediction = velocity(model, state, times, condition, style_id, time_scale=time_scale)
            state = state + prediction.float() / steps
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Non-finite student rollout after Euler step {k + 1}")
        return [saved[k] for k in indices]
    finally:
        model.train(was_training)


def initialize_student(model_config, checkpoint, build_model, *, warm_start=False):
    """Only class_embedding.weight may be absent from the single-style teacher."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = dict(payload["model"])
    model = build_model(model_config)
    if warm_start and payload.get("style_to_index") != dict(zip(STYLES, range(3))):
        raise ValueError("Warmup checkpoint style mapping differs")
    if "model_config" in payload:
        expected_config = dict(model_config)
        if not warm_start:
            expected_config.pop("num_class_embeds", None)
        if payload["model_config"] != expected_config:
            raise ValueError("Initialization checkpoint architecture differs")
    if not warm_start:
        if "class_embedding.weight" in state:
            raise ValueError("Initial WenKai teacher unexpectedly has style embeddings")
        expected = set(model.state_dict()) - {"class_embedding.weight"}
        if set(state) != expected:
            raise ValueError("Teacher backbone parameter keys differ from student")
        state["class_embedding.weight"] = torch.zeros_like(model.class_embedding.weight)
    model.load_state_dict(state, strict=True)
    return model


def new_ema(model):
    return deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters(), strict=True):
        target.lerp_(source.detach(), 1 - decay)
    for target, source in zip(ema.buffers(), model.buffers(), strict=True):
        target.copy_(source)


def assert_finite(value, device, label):
    finite = torch.tensor(int(torch.isfinite(value).all()), device=device)
    if dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError(f"Non-finite {label}")
