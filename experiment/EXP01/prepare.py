#!/usr/bin/env python3
"""Pinned neural centerlines, rendered one glyph at a time; no extractor training."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
import time

import requests

import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize
import torch
from torch import nn
from tqdm import tqdm

from fm import (HERE, REPO, EXTRACTOR_REVISION, EXTRACTOR_SHA256, FONT_SHA256,
                check_manifest, load_config, sha256, write_json)

# Architecture from the pinned model's inference.py (not executable remote code).
class CenterlineUNet(nn.Module):
    WIDTHS = (32, 64, 128, 256)

    def __init__(self):
        super().__init__()
        widths = self.WIDTHS
        self.encoder = nn.ModuleList(self.block(a, b) for a, b in zip((1, *widths[:-1]), widths))
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, 2)
                                     for a, b in zip(reversed(widths[1:]), reversed(widths[:-1])))
        self.decoder = nn.ModuleList(self.block(2 * w, w) for w in reversed(widths[:-1]))
        self.output = nn.Conv2d(widths[0], 1, 1)

    @staticmethod
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b),
                             nn.SiLU(inplace=True), nn.Conv2d(b, b, 3, padding=1, bias=False),
                             nn.GroupNorm(8, b), nn.SiLU(inplace=True))

    def forward(self, x):
        skips = []
        for layer in self.encoder[:-1]:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoder[-1](x)
        for up, decoder, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.output(x)


def download_extractor(destination):
    if destination.exists():
        if sha256(destination) != EXTRACTOR_SHA256:
            raise ValueError(f"Existing extractor has unexpected SHA256: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pt.download")
    url = ("https://huggingface.co/wkrfugs/calligen-centerline-extractor-v2/resolve/"
           f"{EXTRACTOR_REVISION}/best.pt")
    try:
        for attempt in range(3):
            try:
                with requests.get(url + "?download=true", stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            if chunk:
                                stream.write(chunk)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                print(f"Extractor download interrupted; retry {attempt + 1}/2", flush=True)
                time.sleep(attempt + 1)
        if sha256(temporary) != EXTRACTOR_SHA256:
            raise ValueError("Downloaded extractor failed SHA256 verification")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def make_records(font, seed):
    chars = json.loads((REPO / "unique_chars.json").read_text())
    with TTFont(font) as tt:
        coverage = tt.getBestCmap()
    supported = sorted(ch for ch in chars if ord(ch) in coverage)
    if len(supported) != 3502 or len(supported) != len(chars):
        raise ValueError("EXP01 expects the complete pinned 3502-character WenKai coverage")
    rng = random.Random(seed)
    rng.shuffle(supported)
    a, b = int(len(supported) * .9), int(len(supported) * .95)
    splits = {"train": supported[:a], "val": supported[a:b], "test": supported[b:]}
    records = []
    for split, chars in splits.items():
        examples = [(ch, "H") for ch in chars]
        for _ in range({"train": 4500, "val": 250, "test": 250}[split]):
            count = rng.choices([2, 3, 4, 5], weights=[.3, .3, .2, .2])[0]
            text = "".join(rng.sample(chars, count))
            layout = rng.choices(["H", "V", "SL", "SR"], weights=[.35, .35, .15, .15])[0]
            examples.append((text, layout))
        for index, (text, layout) in enumerate(examples):
            stem = f"{index:05d}_{text}"
            records.append({"split": split, "text": text, "layout": layout,
                            "target": f"{split}/target/{stem}.png",
                            "source": f"{split}/skeleton/{stem}.png"})
    return splits, records


def render_glyph(char, font):
    image = Image.new("L", (512, 512), 255)
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), char, font=font)
    draw.text((256 - (box[0] + box[2]) / 2, 256 - (box[1] + box[3]) / 2), char, font=font, fill=0)
    bounds = Image.fromarray(255 - np.asarray(image)).getbbox()
    if bounds is None or min(bounds[:2]) < 16 or max(bounds[2:]) > 496:
        raise ValueError(f"Blank or clipped canonical glyph: {char}")
    return image


def resize_foreground(mask, size):
    # BOX + positive threshold preserves a thin line that falls between target pixels.
    # Apply the pretrained model's 0.65 threshold BEFORE shrinking multi-glyph layouts.
    return np.asarray(Image.fromarray(mask.astype(np.float32), mode="F").resize(
        size, Image.Resampling.BOX)) > 0


def compose(text, layout, glyphs):
    items = []
    for char in text:
        real, mask = glyphs[char]
        size = tuple(max(1, round(v / len(text))) for v in real.size)
        items.append((real.resize(size, Image.Resampling.LANCZOS), resize_foreground(mask, size)))
    cell = max(max(real.size) for real, _ in items) + 8
    count = len(items)
    width = cell * count if layout != "V" else cell
    height = cell * count if layout in ("V", "SL", "SR") else cell
    canvas, foreground = Image.new("L", (width, height), 255), np.zeros((height, width), bool)
    for index, (real, mask) in enumerate(items):
        col = count - index - 1 if layout == "SR" else (0 if layout == "V" else index)
        row = index if layout in ("V", "SL", "SR") else 0
        x, y = col * cell + (cell - real.width) // 2, row * cell + (cell - real.height) // 2
        canvas.paste(real, (x, y))
        foreground[y:y + real.height, x:x + real.width] |= mask
    box = Image.fromarray(255 - np.asarray(canvas)).getbbox()
    canvas = canvas.crop(box)
    foreground = foreground[box[1]:box[3], box[0]:box[2]]
    canvas.thumbnail((416, 416), Image.Resampling.LANCZOS)
    foreground = resize_foreground(foreground, canvas.size)
    target = Image.new("L", (512, 512), 255)
    x, y = (512 - canvas.width) // 2, (512 - canvas.height) // 2
    target.paste(canvas, (x, y))
    condition = np.zeros((512, 512), bool)
    condition[y:y + canvas.height, x:x + canvas.width] = foreground
    condition = skeletonize(condition).astype(np.uint8)
    condition = cv2.dilate(condition, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if (not condition.any() or np.any(condition[:32]) or np.any(condition[-32:])
            or np.any(condition[:, :32]) or np.any(condition[:, -32:])):
        raise ValueError(f"Empty or clipped composition: {text}/{layout}")
    return target, Image.fromarray(np.where(condition, 0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(4)
    root, font = Path(config["data_root"]), Path(config["font"])
    if sha256(font) != FONT_SHA256:
        raise ValueError("Font is not pinned WenKai Regular v1.530")
    data = root / "data"
    splits, records = make_records(font, config["seed"])
    skeleton_config = {"extractor_revision": EXTRACTOR_REVISION, "weights_sha256": EXTRACTOR_SHA256,
                       "input_size": 256, "threshold": .65, "kernel_size": 3,
                       "renderer": "per_glyph_512_margin48_v1", "resize": "foreground_box_any_then_thin"}
    fingerprint_input = {"font_sha256": FONT_SHA256, "seed": config["seed"],
                         "skeleton": skeleton_config, "records": records}
    import hashlib
    fingerprint = hashlib.sha256(json.dumps(fingerprint_input, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (data / "manifest.json").is_file():
        manifest = check_manifest(data)
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("Existing data use different settings; preserve them and choose a new data_root")
        for row in tqdm(manifest["samples"], desc="Verify cached pairs"):
            for key in ("source", "target"):
                if sha256(data / row[key]) != row[f"{key}_sha256"]:
                    raise ValueError(f"Cached image changed: {row[key]}")
        print("Verified and reusing 8502 neural-centerline pairs", flush=True)
        return
    weights = root / "pretrained/centerline-extractor-v2.pt"
    download_extractor(weights)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if abs(float(checkpoint["threshold"]) - .65) > 1e-6:
        raise ValueError("Extractor threshold differs from the pinned card")
    device = torch.device(args.device)
    model = CenterlineUNet().to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    font_obj = ImageFont.truetype(str(font), 400)
    chars = sorted(char for pool in splits.values() for char in pool)
    rendered = {char: render_glyph(char, font_obj) for char in chars}
    density_sorted = sorted(splits["train"], key=lambda c: (np.asarray(rendered[c]) < 128).sum())
    selected = {density_sorted[round(i * (len(density_sorted) - 1) / 29)] for i in range(30)}
    glyphs, qc = {}, []
    for start in tqdm(range(0, len(chars), 32), desc="Offline frozen extractor"):
        batch_chars = chars[start:start + 32]
        pixels = np.stack([np.asarray(rendered[c].resize((256, 256), Image.Resampling.LANCZOS),
                                      dtype=np.float32) for c in batch_chars])
        inputs = torch.from_numpy(1 - pixels / 255).unsqueeze(1).to(device)
        with torch.inference_mode():
            probabilities = model(inputs).sigmoid()[:, 0].cpu().numpy()
        for char, probability in zip(batch_chars, probabilities):
            real = rendered[char]
            mask = probability >= .65
            if not mask.any():
                raise ValueError(f"Extractor returned empty glyph: {char}")
            mask = resize_foreground(mask, (512, 512))
            box = Image.fromarray(255 - np.asarray(real)).getbbox()
            glyphs[char] = (real.crop(box), mask[box[1]:box[3], box[0]:box[2]])
            if not glyphs[char][1].any():
                raise ValueError(f"Extractor centerline lies outside the glyph: {char}")
            if char in selected:
                heat = Image.fromarray((probability * 255).round().astype(np.uint8)).resize((512, 512))
                line = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
                qc.append((char, real.copy(), heat, line))
    del model, rendered
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for row in tqdm(records, desc="Compose and save 8502 aligned pairs"):
        target, source = compose(row["text"], row["layout"], glyphs)
        for key, image in (("source", source), ("target", target)):
            path = data / row[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, compress_level=1)
            row[f"{key}_sha256"] = sha256(path)
    sheet = Image.new("RGB", (4 * 128, len(qc) * 152), "white")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(str(font), 18)
    for index, (char, real, heat, line) in enumerate(qc):
        final, standardized = compose(char, "H", glyphs)
        draw.text((4, index * 152), f"{char}  target / heatmap / threshold / final condition", fill="black", font=label_font)
        for col, image in enumerate((real, heat, line, standardized)):
            sheet.paste(image.resize((128, 128)).convert("RGB"), (col * 128, index * 152 + 24))
    sheet.save(HERE / "data_qc.png")
    manifest = {"font": str(font), "font_version": "v1.530", "font_sha256": FONT_SHA256,
                "size": 512, "kernel_size": 3, "seed": config["seed"], "mixes": 5000,
                "characters": splits, "skeleton": skeleton_config,
                "fingerprint": fingerprint, "samples": records}
    write_json(data / "manifest.json", manifest)
    check_manifest(data)
    write_json(HERE / "data_report.json", {"pairs": len(records), "fingerprint": fingerprint,
               "manifest_sha256": sha256(data / "manifest.json"), "qc": str(HERE / "data_qc.png"),
               "extractor_sha256": EXTRACTOR_SHA256, "font_sha256": FONT_SHA256,
               "splits": {s: sum(row["split"] == s for row in records) for s in splits}})
    print("Data ready. QC image:", HERE / "data_qc.png", flush=True)


if __name__ == "__main__":
    main()
