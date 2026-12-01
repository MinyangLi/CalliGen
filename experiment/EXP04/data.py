"""Read-only, character-isolated access to the three EXP04 source datasets."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from experiment.EXP01.fm import grayscale_tensor

STYLES = ("wenkai", "xingshu", "caoshu")
SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {
    "wenkai": {"train": 7638, "val": 425, "test": 426},
    "xingshu": {"train": 7649, "val": 425, "test": 426},
    "caoshu": {"train": 7649, "val": 425, "test": 426},
}


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def common_characters(config):
    path = Path(config["character_file"])
    if config.get("character_sha256") and file_sha256(path) != config["character_sha256"]:
        raise ValueError("Common character list changed")
    values = json.loads(path.read_text())
    if len(values) != len(set(values)):
        raise ValueError("Duplicate common characters")
    return set(values)


def read_manifest(config, style):
    if style not in STYLES:
        raise ValueError(f"Unknown source style: {style}")
    settings = config["styles"][style]
    root = Path(settings["dataset_root"]).resolve()
    path = root / "manifest.json"
    if settings.get("manifest_sha256") and file_sha256(path) != settings["manifest_sha256"]:
        raise ValueError(f"{style}: source manifest changed")
    manifest = json.loads(path.read_text())
    common = common_characters(config)
    pools = {s: set(manifest["characters"][s]) & common for s in SPLITS}
    if set.union(*pools.values()) != common:
        raise ValueError(f"{style}: common character coverage differs")
    if any(pools[a] & pools[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError(f"{style}: character leakage")
    rows = [r for r in manifest["samples"] if set(r["text"]) <= common]
    for row in rows:
        if row["split"] not in SPLITS or not row["text"] or not set(row["text"]) <= pools[row["split"]]:
            raise ValueError(f"{style}: invalid sample character split")
        for kind in ("source", "target"):
            path = (root / row[kind]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"{style}: image escapes source dataset")
    return root, manifest, pools, rows


class StylePairs(Dataset):
    """Original matched pairs; target always belongs to source_style, including KD."""
    def __init__(self, config, style, split, augment=False):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "train":
            raise ValueError("Only training pairs may be augmented")
        self.root, self.manifest, self.pools, rows = read_manifest(config, style)
        self.rows = [r for r in rows if r["split"] == split]
        if not self.rows:
            raise ValueError(f"Empty {style}/{split} dataset")
        self.style, self.split, self.augment = style, split, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["source"]) as image:
            condition = image.convert("L")
        with Image.open(self.root / row["target"]) as image:
            target = image.convert("L")
        if condition.size != (512, 512) or target.size != condition.size:
            raise ValueError("Expected aligned 512x512 source pairs")
        if self.augment:
            angle = random.uniform(-5, 5)
            shift = (random.randint(-12, 12), random.randint(-12, 12))
            condition = condition.rotate(angle, Image.Resampling.NEAREST, translate=shift, fillcolor=255)
            target = target.rotate(angle, Image.Resampling.BICUBIC, translate=shift, fillcolor=255)
        return {"condition": grayscale_tensor(condition), "target": grayscale_tensor(target),
                "name": row["target"], "text": row["text"], "source_style": self.style,
                "style_id": STYLES.index(self.style)}


def source_schedule(style, batch_size=8):
    """Exact half matched / quarter each other source, independent of target pixels."""
    if style not in STYLES or batch_size < 4 or batch_size % 4:
        raise ValueError("KD source batch must be a positive multiple of four")
    return [style] * (batch_size // 2) + [other for other in STYLES if other != style for _ in range(batch_size // 4)]


def fixed_probes(dataset, count_per_kind=15):
    """Stable name-hash selection within split, never sample from another split."""
    selected = []
    for single in (True, False):
        candidates = [i for i, row in enumerate(dataset.rows) if (len(row["text"]) == 1) == single]
        candidates.sort(key=lambda i: hashlib.sha256(dataset.rows[i]["target"].encode()).hexdigest())
        if len(candidates) < count_per_kind:
            raise ValueError("Not enough single/multi examples for fixed probes")
        selected.extend(candidates[:count_per_kind])
    return selected


def validate_sources(config, full=True, enforce_counts=True):
    """Audit shared character ownership and source hashes without modifying assets."""
    common = common_characters(config)
    if enforce_counts and len(common) != 3500:
        raise ValueError("EXP04 requires the common 3500-character set")
    report = {"character_sha256": file_sha256(config["character_file"]), "styles": {}, "full_image_audit": full}
    ownership = None
    for style in STYLES:
        settings = config["styles"][style]
        root, manifest, pools, rows = read_manifest(config, style)
        if ownership is None:
            ownership = pools
        elif pools != ownership:
            raise ValueError(f"{style}: character changes split across fonts")
        if manifest.get("size") != 512:
            raise ValueError(f"{style}: source resolution changed")
        counts = {s: sum(row["split"] == s for row in rows) for s in SPLITS}
        if enforce_counts and counts != EXPECTED_COUNTS[style]:
            raise ValueError(f"{style}: unexpected filtered sample counts {counts}")
        checkpoint_hash = file_sha256(settings["checkpoint"])
        if checkpoint_hash != settings["checkpoint_sha256"]:
            raise ValueError(f"{style}: frozen teacher checkpoint changed")
        checked = 0
        for row in rows:
            for kind in ("source", "target"):
                path = root / row[kind]
                if not path.is_file():
                    raise FileNotFoundError(path)
                if full:
                    if file_sha256(path) != row[kind + "_sha256"]:
                        raise ValueError(f"{style}: source image changed: {row[kind]}")
                    with Image.open(path) as image:
                        pixels = np.asarray(image.convert("L"))
                        if image.size != (512, 512) or not (pixels < 128).any():
                            raise ValueError(f"{style}: invalid source image: {row[kind]}")
                    checked += 1
        report["styles"][style] = {"dataset_root": str(root), "manifest_sha256": file_sha256(root / "manifest.json"),
            "teacher_sha256": checkpoint_hash, "counts": counts,
            "characters": {s: len(pools[s]) for s in SPLITS}, "images_hashed": checked,
            "font_sha256": manifest.get("font_sha256"), "skeleton": manifest.get("skeleton")}
    report["passed"] = True
    return report
