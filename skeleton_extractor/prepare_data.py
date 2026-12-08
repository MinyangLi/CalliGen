import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import tempfile
import unicodedata
import zipfile

import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SIZE = 256
SEED = 42
SPLITS = ("train", "val", "test")
FONTS = {
    "mashanzheng": "regular",
    "zhimangxing": "running",
    "liujianmaocao": "cursive",
}
cv2.setNumThreads(0)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def stable_seed(text):
    return int.from_bytes(hashlib.blake2b(f"{SEED}/{text}".encode(), digest_size=8).digest(), "little")


def character(value):
    return unicodedata.normalize("NFC", value.strip())


def is_hanzi(char):
    return len(char) == 1 and unicodedata.name(char, "").startswith("CJK UNIFIED IDEOGRAPH")


def normalize(strokes, y_up=False):
    flat = np.asarray([p for stroke in strokes for p in stroke], dtype=np.float32)
    if y_up:
        flat[:, 1] *= -1
    low = flat.min(axis=0)
    high = flat.max(axis=0)
    aspect = 208 / max(float((high - low).max()), 1)
    points = np.rint((flat - (high + low) / 2) * aspect + (SIZE - 1) / 2).astype(np.int16)
    cuts = np.cumsum([len(stroke) for stroke in strokes[:-1]])
    return [part.tolist() for part in np.split(points, cuts)]


def read_pot_records(raw):
    offset = 0
    index = 0
    while offset < len(raw):
        size, tag, strokes = struct.unpack_from("<HIH", raw, offset)
        end = offset + size
        if size < 16 or size % 4 or end > len(raw):
            raise ValueError(f"Invalid POT record size at byte {offset}")
        if tag <= 0xFFFF:
            try:
                decoded = tag.to_bytes(2, "big").decode("gb18030")
            except UnicodeDecodeError:
                decoded = ""
            if is_hanzi(decoded):
                yield character(decoded), index, offset + 8, end, strokes
        offset = end
        index += 1


def decode_pot_strokes(raw, start, end, count):
    strokes = []
    points = []
    for x, y in struct.iter_unpack("<hh", memoryview(raw)[start:end]):
        if (x, y) == (-1, 0):
            if not points:
                raise ValueError("Empty POT stroke")
            strokes.append(points)
            points = []
        elif (x, y) == (-1, -1):
            if points or len(strokes) != count:
                raise ValueError("Invalid POT stroke boundaries")
            return strokes
        else:
            points.append((x, y))
    raise ValueError("Missing POT character terminator")


def read_fonts(root):
    fonts = {}
    for font_id, style in FONTS.items():
        path, = (root / "raw/fonts" / font_id).glob("*.ttf")
        with TTFont(path) as font:
            known = {
                chr(code) for code, name in font.getBestCmap().items()
                if name != ".notdef" and is_hanzi(chr(code))
            }
        fonts[font_id] = (style, path, known)
    return fonts


def split_characters(universe, reserve):
    shuffled = sorted(universe - reserve, key=lambda char: (stable_seed(char), char))
    train_size = round(0.8 * len(universe))
    val_size = round(0.1 * len(universe))
    by_split = {
        "train": shuffled[:train_size],
        "val": shuffled[train_size:train_size + val_size],
        "test": shuffled[train_size + val_size:] + sorted(reserve),
    }
    return {char: split for split, chars in by_split.items() for char in chars}


def sample_casia(archive_path, writer_count, quotas, assigned):
    result = []
    rng = random.Random(stable_seed(archive_path.name))
    total = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(name for name in archive.namelist() if name.lower().endswith(".pot"))
        rng.shuffle(members)
        for writer_index, member in enumerate(members[:writer_count]):
            records = defaultdict(list)
            raw = archive.read(member)
            for char, index, start, end, stroke_count in read_pot_records(raw):
                split = assigned.get(char)
                if split in quotas:
                    records[split].append((char, index, start, end, stroke_count))
            for split, quota in quotas.items():
                base, extra = divmod(quota, writer_count)
                count = base + (writer_index < extra)
                rng.shuffle(records[split])
                for char, index, start, end, stroke_count in records[split][:count]:
                    writer = Path(member).stem
                    strokes = decode_pot_strokes(raw, start, end, stroke_count)
                    result.append({
                        "path_id": f"casia_{writer}_{index:04d}",
                        "character": char,
                        "source": "casia_olhwdb_1_1",
                        "source_record": f"{archive_path.name}:{member}:{index}",
                        "writer_id": writer,
                        "split": split,
                        "strokes_xy": normalize(strokes),
                    })
                    total[split] += 1
    if any(total[split] != quota for split, quota in quotas.items()):
        raise ValueError(f"CASIA quotas not reached for {archive_path}: {total} vs {quotas}")
    return result


def save_png(path, pixels):
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Could not write {path}")


def rasterize_stroke(canvas, points, width, rng):
    if len(points) == 1:
        cv2.circle(canvas, tuple(points[0]), max(1, round(width / 2)), 255, -1, cv2.LINE_AA)
        return
    widths = rng.uniform(0.72, 1.32, 4) * width
    widths[0] *= rng.uniform(0.6, 1.05)
    widths[-1] *= rng.uniform(0.42, 1.35)
    # Overlap neighboring subpaths so width changes preserve the supplied connections.
    indices = np.linspace(0, len(points) - 1, num=5).astype(int)
    for index, stroke_width in enumerate(widths):
        piece = points[indices[index]:indices[index + 1] + 1]
        thickness = max(2, round(stroke_width))
        if len(piece) <= 1:
            cv2.circle(canvas, tuple(piece[0]), max(1, thickness // 2), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [piece], False, 255, thickness, cv2.LINE_AA)


def render_path(job):
    row, folder = job
    path_id = row["path_id"]
    points = [np.asarray(stroke, dtype=np.int32) for stroke in row["strokes_xy"]]
    center = np.zeros((SIZE, SIZE), np.uint8)
    for stroke in points:
        if len(stroke) == 1:
            x, y = stroke[0]
            center[y, x] = 1
        else:
            cv2.polylines(center, [stroke], False, 1, 1, cv2.LINE_8)
    distance = cv2.distanceTransform(1 - center, cv2.DIST_L2, cv2.DIST_MASK_5)
    target = np.rint(255 * np.exp(-(distance ** 2) / (2 * 1.25 ** 2))).astype(np.uint8)
    label_name = f"{path_id}.png"
    save_png(folder / "heatmaps" / label_name, target)

    samples = []
    widths = ((3, 8), (7, 14), (12, 20), (5, 16))
    variant_count = 4 if row["split"] == "train" else 1
    for index in range(variant_count):
        name = f"{path_id}_v{index}"
        seed = stable_seed(name)
        rng = np.random.default_rng(seed)
        ink = np.zeros((SIZE, SIZE), np.uint8)
        preset = index if variant_count > 1 else seed % len(widths)
        base_width = rng.uniform(*widths[preset])
        for stroke in points:
            rasterize_stroke(ink, stroke, base_width * rng.uniform(0.68, 1.2), rng)
        if preset == 3:
            variation = rng.uniform(0.55, 1.0, (SIZE, SIZE)).astype(np.float32)
            ink = (ink * variation).astype(np.uint8)
        body = (255 - ink * rng.uniform(0.68, 1.0)).astype(np.uint8)
        if rng.random() < 0.6:
            body = cv2.GaussianBlur(body, (3, 3), rng.uniform(0.35, 0.8))
        noise = rng.normal(0, rng.uniform(0, 2.3), (SIZE, SIZE)).astype(np.float32)
        body = np.clip(body.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if np.count_nonzero(body[center == 1] < 195) < 0.98 * np.count_nonzero(center):
            raise ValueError(f"Rendered ink and centerline differ: {name}")
        image_name = f"{name}.png"
        save_png(folder / "images" / image_name, body)
        samples.append({
            "sample_id": name,
            "path_id": path_id,
            "character": row["character"],
            "source": row["source"],
            "split": row["split"],
            "render_seed": seed,
            "image": f"extractor/images/{image_name}",
            "heatmap": f"extractor/heatmaps/{label_name}",
        })
    return samples


def render_fonts(folder, fonts, assigned):
    folder.mkdir()
    (folder / "glyphs").mkdir()
    common = set.intersection(*(item[2] for item in fonts.values()))
    rng = random.Random(SEED)
    chars = []
    for split, count in (("train", 1600), ("val", 200), ("test", 200)):
        population = sorted(c for c in common if assigned.get(c) == split)
        chars += rng.sample(population, count)
    records = []
    for font_id, (style, path, _) in fonts.items():
        font = ImageFont.truetype(str(path), 256)
        for char in chars:
            x0, y0, x1, y1 = font.getbbox(char)
            initial = Image.new("L", (x1 - x0 + 6, y1 - y0 + 6), 255)
            ImageDraw.Draw(initial).text((3 - x0, 3 - y0), char, font=font, fill=0)
            bounds = ImageOps.invert(initial).getbbox()
            if bounds is None:
                raise ValueError(f"Empty glyph for {font_id}: {char}")
            glyph = ImageOps.contain(initial.crop(bounds), (208, 208), Image.Resampling.LANCZOS)
            image = Image.new("L", (SIZE, SIZE), 255)
            image.paste(glyph, ((SIZE - glyph.width) // 2, (SIZE - glyph.height) // 2))
            sample_id = f"{font_id}_u{ord(char):04x}"
            image.save(folder / "glyphs" / f"{sample_id}.png", compress_level=2)
            records.append({
                "sample_id": sample_id,
                "character": char,
                "font_id": font_id,
                "script_style": style,
                "split": assigned[char],
                "glyph": f"font_pairs/glyphs/{sample_id}.png",
            })
        print("FONT", font_id, len(chars), flush=True)
    write_jsonl(folder / "glyphs.jsonl", records)


def prepare(root, workers):
    targets = ("paths", "splits", "extractor", "font_pairs")
    if any((root / name).exists() for name in targets):
        raise FileExistsError("Prepared dataset directories already exist")
    fonts = read_fonts(root)
    raw_hanzi = read_jsonl(root / "raw/make_me_a_hanzi/graphics.txt")
    archive_dir = root / "raw/casia_olhwdb_1_1"
    with zipfile.ZipFile(archive_dir / "Pot1.1Train.zip") as archive:
        writer, *_ = sorted(name for name in archive.namelist() if name.lower().endswith(".pot"))
        casia_chars = {rec[0] for rec in read_pot_records(archive.read(writer))}
    hcsu = read_jsonl(root / "review/hcsu_tie/annotations.jsonl")
    held_out = {character(row["character"]) for row in hcsu if is_hanzi(character(row["character"]))}
    universe = (
        {character(row["character"]) for row in raw_hanzi} | casia_chars | held_out |
        set.intersection(*(item[2] for item in fonts.values()))
    )
    assigned = split_characters(universe, held_out)
    print("CHARACTERS", Counter(assigned.values()), "HCSU forced test", len(held_out), flush=True)

    paths = []
    for row in raw_hanzi:
        raw_char = row["character"]
        char = character(raw_char)
        paths.append({
            "path_id": f"mmh_u{ord(raw_char):04x}",
            "character": char,
            "source": "make_me_a_hanzi",
            "source_record": f"graphics.txt:{raw_char}",
            "writer_id": None,
            "split": assigned[char],
            "strokes_xy": normalize(row["medians"], y_up=True),
        })
    vector_train = sum(row["split"] == "train" for row in paths)
    paths += sample_casia(archive_dir / "Pot1.1Train.zip", 32, {"train": 10000 - vector_train, "val": 320}, assigned)
    paths += sample_casia(archive_dir / "Pot1.1Test.zip", 16, {"test": 320}, assigned)
    if len({row["path_id"] for row in paths}) != len(paths):
        raise ValueError("Duplicate path identifier")
    print("PATHS", Counter((row["source"], row["split"]) for row in paths), flush=True)
    print("CASIA WRITERS", {
        split: len({row["writer_id"] for row in paths if row["split"] == split and row["writer_id"]})
        for split in SPLITS
    }, flush=True)

    with tempfile.TemporaryDirectory(prefix=".build-data-", dir=root) as build:
        stage = Path(build)
        for name in ("paths", "splits", "extractor/images", "extractor/heatmaps"):
            (stage / name).mkdir(parents=True, exist_ok=True)
        render_fonts(stage / "font_pairs", fonts, assigned)
        write_jsonl(stage / "paths/paths.jsonl", paths)
        for split in SPLITS:
            chars = sorted(c for c, selected in assigned.items() if selected == split)
            (stage / "splits" / f"{split}.txt").write_text("\n".join(chars) + "\n", encoding="utf-8")
        extractor = stage / "extractor"
        with ProcessPoolExecutor(max_workers=workers) as pool, (extractor / "pairs.jsonl").open("w", encoding="utf-8") as out:
            jobs = ((row, extractor) for row in paths)
            counts = Counter()
            for index, samples in enumerate(pool.map(render_path, jobs, chunksize=16), 1):
                for sample in samples:
                    counts[sample["split"]] += 1
                    out.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                if index % 1000 == 0 or index == len(paths):
                    print("RENDERED PATHS", index, "/", len(paths), flush=True)
        if counts["train"] != 40000 or min(counts.values()) <= 0:
            raise ValueError(f"Unexpected extractor split counts: {counts}")
        for name in targets:
            (stage / name).rename(root / name)
        print("EXTRACTOR DATA READY", dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.root, args.workers)
