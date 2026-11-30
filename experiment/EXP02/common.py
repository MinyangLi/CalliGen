"""EXP02 paths, differentiable frozen-extractor loss and independent geometry metrics."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
# EXP01's standalone prepare.py imports its sibling `fm` by its script name.
# Keep that compatibility local to EXP02; no EXP01 source needs changing.
sys.path.append(str(REPO / "experiment/EXP01"))
from experiment.EXP01.fm import (BestOnly, EvalShard, FontPairs, autocast, build_model,
    check_manifest, image_metrics, learning_rate, probability_path, sample, sha256,
    update_ema, velocity, write_json, EXTRACTOR_SHA256)
from experiment.EXP01.prepare import CenterlineUNet

ARMS = ("control", "consistency")
METRICS = ("l1", "ssim", "ink_iou", "white_l1", "skeleton_l1", "geometry_f1")


def load_config(path=None):
    path = Path(path or HERE / "config.json").resolve()
    incoming = json.loads(path.read_text())
    if "base_config" in incoming:
        base = json.loads((path.parent / incoming.pop("base_config")).read_text())
        training = {**base["training"], **incoming.pop("training", {})}
        config = {**base, **incoming, "training": training}
    else:
        config = incoming
    root = Path(config["data_root"]).resolve()
    initial = Path(config["initial_checkpoint"]).resolve()
    protected = initial.parent.parent
    if (not root.is_relative_to(Path("/data")) or root == protected
            or root.is_relative_to(protected) or protected.is_relative_to(root)):
        raise ValueError("EXP02 must have a separate /data directory; EXP01 is read-only")
    data = Path(config["dataset_root"]).resolve()
    if data.is_relative_to(root) or root.is_relative_to(data):
        raise ValueError("The shared dataset and EXP02 output directories must be separate")
    t = config["training"]
    if t["batch_per_gpu"] * 2 * t["gradient_accumulation"] != t["global_batch"]:
        raise ValueError("Global batch must equal two GPUs * microbatch * accumulation")
    if t["global_batch"] != 16 or t["precision"] != "bf16":
        raise ValueError("EXP02 is audited for global batch16 and BF16")
    if config["sampling"]["method"] != "euler" or config["sampling"]["steps"] != 32:
        raise ValueError("Checkpoint selection must use Euler32")
    if any(t[k] < 1 for k in ("max_steps", "validation_interval", "log_interval")):
        raise ValueError("Training intervals must be positive")
    c = config["consistency"]
    if not (0 <= c["minimum_time"] < 1 and c["weight"] >= 0 and c["ramp_steps"] >= 1
            and c["size"] == 256 and c["tolerance"] == 1 and c["epsilon"] > 0):
        raise ValueError("Invalid consistency settings")
    return config


def checkpoint_path(config, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    return Path(config["data_root"]) / arm / "checkpoints/best.pt"


def verify_sources(config, full_data=False):
    if sha256(config["initial_checkpoint"]) != config["initial_sha256"]:
        raise ValueError("EXP01 initialization checkpoint changed")
    if sha256(config["extractor_checkpoint"]) != EXTRACTOR_SHA256:
        raise ValueError("Frozen HF extractor hash differs")
    data = Path(config["dataset_root"])
    if sha256(data / "manifest.json") != config["manifest_sha256"]:
        raise ValueError("Dataset manifest changed")
    manifest = check_manifest(data)
    checked = 0
    if full_data:
        for row in manifest["samples"]:
            for kind in ("source", "target"):
                if sha256(data / row[kind]) != row[f"{kind}_sha256"]:
                    raise ValueError(f"Dataset image changed: {row[kind]}")
                checked += 1
    return {"initial_sha256": config["initial_sha256"], "manifest_sha256": config["manifest_sha256"],
            "extractor_sha256": EXTRACTOR_SHA256, "images_hashed": checked}


def load_extractor(config, device):
    payload = torch.load(config["extractor_checkpoint"], map_location="cpu", weights_only=True)
    model = CenterlineUNet()
    model.load_state_dict(payload["model"])
    return model.to(device).eval().requires_grad_(False)


def consistency_weight(step, config):
    c = config["consistency"]
    return c["weight"] * min(max(step, 0) / c["ramp_steps"], 1.)


def tolerant_soft_f1(probability, reference, radius=1, epsilon=1e-6):
    """Per-image soft F1; no threshold, detach, or batch-dependent normalization."""
    kernel = 2 * radius + 1
    near_reference = F.max_pool2d(reference, kernel, 1, radius)
    near_probability = F.max_pool2d(probability, kernel, 1, radius)
    dimensions = (1, 2, 3)
    precision = (probability * near_reference).sum(dimensions) / probability.sum(dimensions).clamp_min(epsilon)
    recall = (reference * near_probability).sum(dimensions) / reference.sum(dimensions).clamp_min(epsilon)
    return 2 * precision * recall / (precision + recall).clamp_min(epsilon)


def roundtrip_loss(extractor, state, prediction, time, condition, config):
    settings = config["consistency"]
    eligible = time >= settings["minimum_time"]
    count = int(eligible.sum().item())
    if count == 0:
        return prediction.float().sum() * 0., 0
    clean = state[eligible].float() + (1 - time[eligible, None, None, None]) * prediction[eligible].float()
    ink = ((1 - clean) / 2).clamp(0, 1)
    size = settings["size"]
    ink = F.interpolate(ink, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    reference = F.adaptive_max_pool2d((1 - condition[eligible].float()) / 2, (size, size))
    # Freeze parameters, never the input Jacobian. FP32 avoids weak BF16 skeleton gradients.
    with torch.autocast(device_type=ink.device.type, enabled=False):
        recovered = extractor(ink.float()).sigmoid()
        scores = tolerant_soft_f1(recovered, reference, settings["tolerance"], settings["epsilon"])
    # Average over the ORIGINAL microbatch, including zero contributions for ineligible t.
    # DDP averaging and accumulation therefore equal a full global-batch masked mean.
    return (1 - scores).sum() / len(time), count


def hard_geometry_f1(output, condition, radius=2):
    """Independent of HF: thin thresholded ink, then match within +/-2px at512."""
    from skimage.morphology import skeletonize, dilation
    predicted = output.detach().float().cpu().numpy()[:, 0] < 0
    source = condition.detach().float().cpu().numpy()[:, 0] < 0
    footprint = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    results = []
    for ink, reference in zip(predicted, source):
        p, r = skeletonize(ink), skeletonize(reference)
        if not r.any():
            results.append(float(not p.any()))
            continue
        if not p.any():
            results.append(0.)
            continue
        precision = np.count_nonzero(p & dilation(r, footprint=footprint)) / np.count_nonzero(p)
        recall = np.count_nonzero(r & dilation(p, footprint=footprint)) / np.count_nonzero(r)
        results.append(float(2 * precision * recall / max(precision + recall, 1e-12)))
    return results


def all_metrics(output, target, condition):
    rows = image_metrics(output, target, condition)
    for row, geometry in zip(rows, hard_geometry_f1(output, condition)):
        row["geometry_f1"] = geometry
    return rows


class Plateau:
    def __init__(self, baseline, settings):
        self.settings = settings
        self.l1_anchor = baseline["l1"]
        self.geometry_anchor = baseline["geometry_f1"]
        self.stale = 0

    def update(self, metrics):
        l1_improved = metrics["l1"] <= self.l1_anchor * (1 - self.settings["l1_relative_improvement"])
        geometry_improved = metrics["geometry_f1"] >= self.geometry_anchor + self.settings["geometry_absolute_improvement"]
        if l1_improved:
            self.l1_anchor = metrics["l1"]
        if geometry_improved:
            self.geometry_anchor = metrics["geometry_f1"]
        self.stale = 0 if l1_improved or geometry_improved else self.stale + 1
        return self.stale >= self.settings["patience"]


def source_hashes():
    sources = [*HERE.glob("*.py"), *HERE.glob("*.sh"), HERE / "config.json",
               REPO / "experiment/EXP01/fm.py", REPO / "experiment/EXP01/prepare.py",
               REPO / "calligen/inference.py", REPO / "web/server/app.py", REPO / "scripts/check_demo.py"]
    return {str(p.relative_to(REPO)): sha256(p) for p in sources}
