#!/usr/bin/env python3
"""Download a pinned OFL font and make character-disjoint paired datasets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from tqdm import tqdm

from generate_data import make_skeleton_from_bitmap, dilate_mask_to_black_strokes

FONT_VERSION = "v1.530"
FONT_URL = f"https://github.com/lxgw/LxgwWenKai/releases/download/{FONT_VERSION}/LXGWWenKai-Regular.ttf"
LICENSE_URL = f"https://raw.githubusercontent.com/lxgw/LxgwWenKai/{FONT_VERSION}/OFL.txt"


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return
    temp = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


@lru_cache(maxsize=64)
def load_font(path, size):
    return ImageFont.truetype(path, size)


def render_text(text, font_path, size=512, layout="H"):
    """Fit the whole composition within a margin, including diagonal layouts."""
    n = len(text)
    font = load_font(str(font_path), max(24, 400 // n))
    canvas = Image.new("L", (size * 2, size * 2), 255)
    draw = ImageDraw.Draw(canvas)
    boxes = [draw.textbbox((0, 0), ch, font=font) for ch in text]
    cell = max(max(b[2] - b[0], b[3] - b[1]) for b in boxes) + 8
    for i, (ch, box) in enumerate(zip(text, boxes)):
        if layout == "V":
            cx, cy = cell / 2, (i + 0.5) * cell
        elif layout == "SL":
            cx, cy = (i + 0.5) * cell, (i + 0.5) * cell
        elif layout == "SR":
            cx, cy = (n - i - 0.5) * cell, (i + 0.5) * cell
        else:
            cx, cy = (i + 0.5) * cell, cell / 2
        draw.text((cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2), ch, font=font, fill=0)
    bbox = Image.fromarray(255 - np.asarray(canvas)).getbbox()
    if bbox is None:
        raise ValueError(f"Font rendered blank text: {text}")
    crop = canvas.crop(bbox)
    # Preserve font stroke scale: shrink only when necessary, never upscale small glyphs.
    crop.thumbnail((size - 64, size - 64), Image.Resampling.LANCZOS)
    result = Image.new("L", (size, size), 255)
    result.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return result


def generate_pair(task):
    font, data_dir, split, index, text, layout, size = task
    real = render_text(text, font, size, layout)
    skeleton = dilate_mask_to_black_strokes(make_skeleton_from_bitmap(np.asarray(real)), 3)
    stem = f"{index:05d}_{text}"
    target = Path(data_dir) / split / "real_samples" / f"{stem}.png"
    source = Path(data_dir) / split / "skeleton" / f"{stem}_dilated_k3.png"
    real.save(target, compress_level=1)
    Image.fromarray(skeleton).save(source, compress_level=1)
    return {"split": split, "text": text, "layout": layout,
            "target": str(target.relative_to(data_dir)), "source": str(source.relative_to(data_dir))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/CalliGen_czy"))
    parser.add_argument("--font", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixes", type=int, default=5000)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    font = args.font or args.root / "fonts/LXGWWenKai-Regular.ttf"
    if args.font is None:
        download(FONT_URL, font)
        download(LICENSE_URL, font.with_name("OFL.txt"))
    font_hash = hashlib.sha256(font.read_bytes()).hexdigest()
    data_dir = args.root / "data"
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing["font_sha256"], existing["seed"], existing["size"], existing["mixes"]) != (font_hash, args.seed, args.size, args.mixes):
            raise ValueError("Existing manifest has different settings. Use a different --root.")
        if all((data_dir / row[key]).is_file() for row in existing["samples"] for key in ("source", "target")):
            print(f"Reusing {len(existing['samples'])} verified pairs from {manifest_path}", flush=True)
            return
    chars = json.loads(Path(__file__).with_name("unique_chars.json").read_text())
    with TTFont(font) as ttfont:
        coverage = ttfont.getBestCmap()
    supported = sorted(ch for ch in chars if ord(ch) in coverage)
    missing = sorted(set(chars) - set(supported))
    rng = random.Random(args.seed)
    rng.shuffle(supported)
    train_end, val_end = int(len(supported) * .9), int(len(supported) * .95)
    splits = {"train": supported[:train_end], "val": supported[train_end:val_end], "test": supported[val_end:]}
    if any(len(pool) < 5 for pool in splits.values()):
        raise ValueError("Font has insufficient Chinese glyph coverage")
    tasks = []
    mix_counts = {"train": int(args.mixes * .9), "val": int(args.mixes * .05)}
    mix_counts["test"] = args.mixes - sum(mix_counts.values())
    for split, pool in splits.items():
        for directory in ("real_samples", "skeleton"):
            (data_dir / split / directory).mkdir(parents=True, exist_ok=True)
        examples = [(ch, "H") for ch in pool]
        for _ in range(mix_counts[split]):
            n = rng.choices([2, 3, 4, 5], weights=[.3, .3, .2, .2])[0]
            text = "".join(rng.sample(pool, n))
            layout = rng.choices(["H", "V", "SL", "SR"], weights=[.35, .35, .15, .15])[0]
            examples.append((text, layout))
        tasks.extend((str(font), str(data_dir), split, i, text, layout, args.size)
                     for i, (text, layout) in enumerate(examples))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        samples = list(tqdm(executor.map(generate_pair, tasks, chunksize=16), total=len(tasks)))
    manifest = {"font": str(font), "font_url": FONT_URL if args.font is None else None,
                "font_version": FONT_VERSION if args.font is None else None,
                "font_sha256": font_hash, "seed": args.seed, "size": args.size,
                "kernel_size": 3, "mixes": args.mixes, "characters": splits,
                "missing_characters": missing, "samples": samples}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"manifest": str(manifest_path), "pairs": len(samples),
                      "splits": {k: sum(row["split"] == k for row in samples) for k in splits},
                      "missing_glyphs": missing, "font_sha256": font_hash}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
