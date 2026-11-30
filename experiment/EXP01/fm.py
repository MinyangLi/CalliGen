"""EXP01 shared CFM mathematics, grayscale data, sampling and best-only artifacts."""
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL_TYPE = "cfm_pixel_unet"
EXTRACTOR_REVISION = "2477f2ea7d5a174b78ff3c96181ac68b5c0b7ecd"
EXTRACTOR_SHA256 = "201dda0fc286a733f4aee193f39d908d930c4e97700af4bf5125937dbff7a1c5"
FONT_SHA256 = "2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b"
STYLE = {"id": "wenkai", "name": "霞鹜文楷", "description": "单字体骨架条件 Flow Matching"}
PREPROCESS = {"size": 512, "kernel_size": 3, "threshold": 128,
              "normalization": "[-1,1]", "channels": 1}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False,
                                         encoding="utf-8") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_config(path=None):
    config = json.loads(Path(path or HERE / "config.json").read_text())
    root = Path(config["data_root"]).resolve()
    if not root.is_relative_to(Path("/data")):
        raise ValueError("All weights and training data must be on /data")
    train = config["training"]
    if train["batch_per_gpu"] * 2 * train["gradient_accumulation"] != train["global_batch"]:
        raise ValueError("Global batch must equal two GPUs * microbatch * accumulation")
    if config["sampling"]["method"] != "euler" or config["sampling"]["steps"] != 32:
        raise ValueError("EXP01 checkpoint selection is locked to Euler 32 steps")
    if train["precision"] != "bf16" or config["model"]["in_channels"] != 2 or config["model"]["out_channels"] != 1:
        raise ValueError("EXP01 requires BF16, one noisy image channel and one condition channel")
    if train["max_steps"] < 1 or train["validation_interval"] < 1 or train["log_interval"] < 1:
        raise ValueError("Step counts and intervals must be positive")
    return config


def build_model(config):
    # Imported lazily so core math/checkpoint tests do not need diffusers.
    from diffusers import UNet2DModel
    return UNet2DModel(**config)


def velocity(model, state, time, condition, time_scale=1000.):
    # Always pass a FLOAT tensor: UNet2DModel casts Python float timesteps to int.
    time = torch.as_tensor(time, device=state.device, dtype=torch.float32)
    if time.ndim == 0:
        time = time.expand(state.shape[0])
    return model(torch.cat((state, condition), dim=1), time * time_scale).sample


def probability_path(target, noise, time):
    time = time.reshape(-1, 1, 1, 1).float()
    return (1 - time) * noise + time * target, target - noise


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def sample_seed(name, seed=42, namespace="val"):
    digest = hashlib.sha256(f"{namespace}:{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 63 - 1)


def fixed_noise(names, shape, seed, namespace):
    # CPU per-sample RNG makes noise independent of batching, rank and device.
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(
        sample_seed(name, seed, namespace))) for name in names])


@torch.inference_mode()
def sample(model, condition, *, steps=32, seed=42, names=None, namespace="val", time_scale=1000.):
    if steps < 1:
        raise ValueError("Sampling steps must be positive")
    names = names if names is not None else ["interactive"] * condition.shape[0]
    state = fixed_noise(names, condition.shape[1:], seed, namespace).to(condition.device)
    for index in range(steps):
        with autocast(condition.device):
            predicted = velocity(model, state, index / steps, condition, time_scale)
        state = state + predicted.float() / steps
        if not torch.isfinite(state).all():
            raise FloatingPointError("Non-finite ODE state")
    return state.clamp(-1, 1)


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, current in zip(ema.parameters(), model.parameters()):
        average.lerp_(current.detach(), 1 - decay)
    for average, current in zip(ema.buffers(), model.buffers()):
        average.copy_(current)


def learning_rate(step, train):
    # step is 0-based; exactly max_steps optimizer updates are executed.
    warmup = train["warmup_steps"]
    if step < warmup:
        return train["learning_rate"] * (step + 1) / max(warmup, 1)
    progress = min(1., (step - warmup) / max(train["max_steps"] - warmup - 1, 1))
    return train["minimum_learning_rate"] + .5 * (
        train["learning_rate"] - train["minimum_learning_rate"]) * (1 + math.cos(math.pi * progress))


def check_manifest(data_dir):
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    if manifest.get("skeleton", {}).get("extractor_revision") != EXTRACTOR_REVISION:
        raise ValueError("Dataset is not the pinned neural-centerline dataset")
    if manifest["skeleton"].get("weights_sha256") != EXTRACTOR_SHA256:
        raise ValueError("Extractor weights hash differs")
    if manifest["font_sha256"] != FONT_SHA256 or manifest["size"] != 512:
        raise ValueError("Font or resolution differs from EXP01")
    pools = {key: set(chars) for key, chars in manifest["characters"].items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if pools[a] & pools[b]:
            raise ValueError(f"Character leakage: {a}/{b}")
    for row in manifest["samples"]:
        if not set(row["text"]) <= pools[row["split"]]:
            raise ValueError(f"Composition leaks characters: {row['text']}")
        for key in ("source", "target"):
            path = Path(data_dir) / row[key]
            if not path.is_file():
                raise FileNotFoundError(path)
    counts = {key: sum(row["split"] == key for row in manifest["samples"]) for key in pools}
    if counts != {"train": 7651, "val": 425, "test": 426}:
        raise ValueError(f"Unexpected data counts: {counts}")
    return manifest


def grayscale_tensor(image):
    return torch.from_numpy(np.array(image.convert("L"), dtype=np.float32).copy()).unsqueeze(0) / 127.5 - 1


def image_from_tensor(tensor):
    if tensor.ndim == 4:
        tensor = tensor[0]
    pixels = ((tensor.detach().float().cpu().squeeze(0).clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(pixels.numpy())


class FontPairs(Dataset):
    def __init__(self, data_dir, split, augment=False):
        self.root, self.augment = Path(data_dir), augment
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.rows = [row for row in manifest["samples"] if row["split"] == split]
        if not self.rows:
            raise ValueError(f"Empty split: {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["source"]) as im:
            source = im.convert("L")
        with Image.open(self.root / row["target"]) as im:
            target = im.convert("L")
        if source.size != (512, 512) or target.size != source.size:
            raise ValueError("Expected aligned 512x512 pairs")
        if self.augment:
            angle = random.uniform(-5, 5)
            shift = (random.randint(-12, 12), random.randint(-12, 12))
            source = source.rotate(angle, Image.Resampling.NEAREST, translate=shift, fillcolor=255)
            target = target.rotate(angle, Image.Resampling.BICUBIC, translate=shift, fillcolor=255)
        return {"condition": grayscale_tensor(source), "target": grayscale_tensor(target),
                "name": row["target"], "text": row["text"]}


class EvalShard(Sampler):
    def __init__(self, dataset, rank=0, world=1):
        self.indices = list(range(rank, len(dataset), world))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def image_metrics(output, target, condition):
    from skimage.metrics import structural_similarity
    output, target, condition = [(x.detach().float().cpu().clamp(-1, 1) + 1) / 2
                                  for x in (output, target, condition)]
    rows = []
    for prediction, real, source in zip(output, target, condition):
        a, b = prediction[0].numpy(), real[0].numpy()
        ink_a, ink_b = a < .5, b < .5
        union = np.count_nonzero(ink_a | ink_b)
        rows.append({"l1": float(np.abs(a - b).mean()),
                     "ssim": float(structural_similarity(a, b, data_range=1.)),
                     "ink_iou": float(np.count_nonzero(ink_a & ink_b) / max(union, 1)),
                     "white_l1": float((1 - b).mean()),
                     "skeleton_l1": float(np.abs(source[0].numpy() - b).mean())})
    return rows


class BestOnly:
    """One EMA model. Atomic replacement; never persist optimizer or raw weights."""
    def __init__(self, path):
        self.path, self.best = Path(path), math.inf

    def update(self, metric, model, *, config, step, manifest_hash):
        if not math.isfinite(metric) or metric >= self.best:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".pt.tmp")
        payload = {"format_version": 2, "model_type": MODEL_TYPE,
                   "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                   "model_config": config["model"], "sampling": config["sampling"],
                   "preprocess": PREPROCESS, "style": STYLE, "step": step,
                   "metric": {"name": "val_l1", "value": metric},
                   "manifest_sha256": manifest_hash, "experiment": config["experiment"], "ema": True}
        try:
            with temporary.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.best = metric
        return True
