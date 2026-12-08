import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from prepare_data import SIZE, read_jsonl, stable_seed, write_jsonl

SCALE = 2
SIDE = SIZE * SCALE
PRESETS = (
    ("fine", (3.0, 5.6), ("pointed", "flat", "round"), (0.78, 0.93), 0.17, 0.15),
    ("round_ink", (5.5, 10.0), ("round",), (0.88, 1.0), 0.28, 0.13),
    ("thick_pointed", (16.0, 26.0), ("pointed", "pointed", "round"), (0.85, 1.0), 0.44, 0.19),
    ("dry_ink", (8.0, 18.0), ("flat", "pointed", "round"), (0.83, 0.98), 0.58, 0.54),
    ("ink_bleed", (13.5, 24.0), ("round", "pointed"), (0.8, 1.0), 0.32, 0.24),
    ("flat_tip", (6.2, 15.0), ("flat",), (0.77, 0.97), 0.45, 0.24),
    ("high_pressure_range", (8.0, 19.0), ("pointed", "round", "flat"), (0.68, 0.91), 0.75, 0.34),
    ("mixed", (4.5, 22.0), ("round", "pointed", "flat"), (0.79, 0.97), 0.49, 0.43),
)
VARIANT_COUNT = {"train": 8, "val": 6, "test": 6}


def sample(stroke):
    xy = np.asarray(stroke, dtype=np.float32)
    keep = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
    xy = xy[keep]
    if len(xy) == 1:
        return xy, np.zeros(1, np.float32)
    arclength = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    stations = np.unique(np.r_[arclength, np.linspace(0, arclength[-1], 2 + int(arclength[-1] / 2.1))])
    points = np.stack([np.interp(stations, arclength, axis) for axis in xy.T], axis=-1)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-4]
    return points[keep], stations[keep]


def pixel_coordinates(xy):
    return np.rint(xy * SCALE + (SCALE - 1) * 0.5).astype(np.int32)


def ink_stroke(mask, sampled, width, spread, ends, rng):
    points, distance = sampled
    if len(points) == 1:
        radius = max(1, round(width * SCALE * 0.45))
        cv2.circle(mask, tuple(pixel_coordinates(points[0])), radius, 255, -1)
        return

    knots = rng.uniform(1 - spread, 1 + spread, size=6)
    radii = width * 0.5 * np.interp(distance / distance[-1], np.linspace(0, 1, len(knots)), knots)
    for cap, from_end in zip(ends, (distance, distance[-1] - distance)):
        if cap == "pointed":
            taper_length = min(distance[-1] * 0.48, rng.uniform(7.0, 20.0))
            tapered = 0.12 + 0.88 * np.minimum(1, from_end / max(taper_length, 0.5)) ** rng.uniform(0.75, 1.35)
            radii *= tapered
    radii = np.clip(radii, 0.65, 20.0)
    delta = np.diff(points, axis=0)
    normal = np.stack((-delta[:, 1], delta[:, 0]), axis=-1) / np.linalg.norm(delta, axis=-1)[:, None]
    start, finish = points[:-1], points[1:]
    start_width, end_width = radii[:-1, None] * normal, radii[1:, None] * normal
    polygons = pixel_coordinates(np.stack((
        start + start_width, finish + end_width, finish - end_width, start - start_width,
    ), axis=1))
    for polygon in polygons:
        cv2.fillConvexPoly(mask, polygon, 255)
    centers = pixel_coordinates(points)
    pixel_radii = np.maximum(1, np.rint(radii * SCALE).astype(np.int32))
    for point, radius in zip(centers[1:-1], pixel_radii[1:-1]):
        cv2.circle(mask, tuple(point), int(radius), 255, -1)
    for cap, index in zip(ends, (0, -1)):
        if cap != "flat":
            cv2.circle(mask, tuple(centers[index]), int(pixel_radii[index]), 255, -1)


def centerline(paths):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for stroke in paths:
        coordinates = np.asarray(stroke, dtype=np.int32)
        if len(coordinates) == 1:
            x, y = coordinates[0]
            mask[y, x] = 1
        else:
            cv2.polylines(mask, [coordinates], False, 1, 1, cv2.LINE_8)
    return mask != 0


def brush_image(sampled, center, index, seed, width_scale=1.0):
    profile, width_band, cap_choices, density_range, spread, texture = PRESETS[index]
    rng = np.random.default_rng(seed)
    width = rng.uniform(*width_band) * width_scale
    tips = Counter()
    mask = np.zeros((SIDE, SIDE), np.uint8)
    for stroke in sampled:
        ends = rng.choice(cap_choices, size=2).tolist()
        tips.update(ends)
        ink_stroke(mask, stroke, width * rng.uniform(0.74, 1.23), spread, ends, rng)
    coverage = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if profile == "ink_bleed":
        coverage = np.maximum(coverage, 0.72 * cv2.GaussianBlur(coverage, (0, 0), rng.uniform(0.9, 2.4)))
    elif index == 1:
        coverage = cv2.GaussianBlur(coverage, (3, 3), rng.uniform(0.36, 0.62))
    density = rng.uniform(*density_range)
    patches = cv2.resize(rng.random((rng.integers(12, 25), rng.integers(12, 25)), dtype=np.float32),
                         (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    grain = cv2.resize(rng.random((rng.integers(25, 52), rng.integers(55, 94)), dtype=np.float32),
                        (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    texture_map = 1.0 - texture * (0.20 * patches + 0.80 * grain ** 1.65)
    if profile == "dry_ink":
        texture_map[grain > rng.uniform(0.60, 0.80)] *= rng.uniform(0.40, 0.66)
    alpha = np.clip(coverage * density * texture_map, 0, 1)
    # Preserve the supplied path through subpixel antialiasing and dry texture.
    alpha[center] = np.maximum(alpha[center], 0.29)
    paper = 255.0 - rng.uniform(0, 3.0) * cv2.resize(rng.random((24, 24), dtype=np.float32),
                                                   (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    image = np.rint(paper * (1.0 - alpha)).astype(np.uint8)
    if np.count_nonzero(image < 190) > 0.59 * image.size and width_scale > 0.6:
        return brush_image(sampled, center, index, seed, width_scale * 0.85)
    if image[center].max() > 182:
        raise ValueError(f"Unusable ink coverage for {profile}, seed {seed}")
    return image, {
        "appearance": profile,
        "mean_width_px": round(width, 3),
        "caps": dict(tips),
        "ink_density": round(density, 4),
        "texture_strength": texture,
    }


def save_png(path, pixels):
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Failed to write {path}")


def render(job):
    row, root = job
    split = row["split"]
    label = row["path_id"]
    skeleton = row["strokes_xy"]
    center = centerline(skeleton)
    if not center.any():
        raise ValueError(f"Empty centerline: {label}")
    distance = cv2.distanceTransform((~center).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    heatmap = np.rint(255 * np.exp(-0.5 * (distance / 1.25) ** 2)).astype(np.uint8)
    if not np.array_equal(heatmap == 255, center):
        raise ValueError(f"Misaligned heatmap: {label}")
    center_name = Path("extractor/centerlines") / split / f"{label}.png"
    label_name = Path("extractor/heatmaps") / split / f"{label}.png"
    save_png(root / center_name, np.where(center, 0, 255).astype(np.uint8))
    save_png(root / label_name, heatmap)
    sampled = [sample(stroke) for stroke in skeleton]
    results, fingerprints = [], set()
    for index in range(VARIANT_COUNT[split]):
        sample_id = f"{label}_v{index}"
        seed = stable_seed(f"handwriting_appearance_v1/{sample_id}")
        image, details = brush_image(sampled, center, index, seed)
        fingerprints.add(hashlib.blake2b(image, digest_size=8).digest())
        name = Path("extractor/images") / split / f"{sample_id}.png"
        save_png(root / name, image)
        results.append({
            "sample_id": sample_id,
            "path_id": label,
            "character": row["character"],
            "writer_id": row["writer_id"],
            "source": row["source"],
            "handwriting_group": row["handwriting_group"],
            "split": split,
            "render_seed": seed,
            "image": str(name),
            "heatmap": str(label_name),
            "centerline": str(center_name),
            **details,
        })
    if len(fingerprints) != len(results):
        raise ValueError(f"Duplicate rendered appearance: {label}")
    return results


def assemble(rows, destination, workers, pilot):
    if destination.exists():
        raise FileExistsError(destination)
    if len({row["path_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate path IDs")
    for field in ("character", "writer_id"):
        assigned = {}
        for row in rows:
            if assigned.setdefault(row[field], row["split"]) != row["split"]:
                raise ValueError(f"Split leakage for {field}={row[field]}")
    groups = Counter((row["split"], row["handwriting_group"]) for row in rows)
    if not pilot and len(groups) != 9:
        raise ValueError("Missing handwriting groups or splits")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="." + destination.name + "-") as folder:
        root = Path(folder)
        splits = {row["split"] for row in rows}
        for category in ("images", "heatmaps", "centerlines"):
            for split in splits:
                (root / "extractor" / category / split).mkdir(parents=True, exist_ok=True)
        write_jsonl(root / "paths.jsonl", rows)
        records = root / "extractor/pairs.jsonl"
        counts, appearances = Counter(), Counter()
        with ProcessPoolExecutor(max_workers=workers) as pool, records.open("w", encoding="utf-8") as file:
            jobs = ((row, root) for row in rows)
            for index, results in enumerate(pool.map(render, jobs, chunksize=6), 1):
                for row in results:
                    counts[row["split"], row["handwriting_group"]] += 1
                    appearances[row["appearance"]] += 1
                    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                if index % 1000 == 0 or index == len(rows):
                    print(f"RENDERED {index}/{len(rows)} paths", flush=True)
        stats = defaultdict(dict)
        for (split, group), paths in groups.items():
            num_pairs = counts[split, group]
            if num_pairs != paths * VARIANT_COUNT[split]:
                raise ValueError(f"Incomplete {split} / {group}")
            stats[split][group] = {"paths": paths, "pairs": num_pairs}
        for split in splits:
            label_count = sum(grp["paths"] for grp in stats[split].values())
            image_count = sum(grp["pairs"] for grp in stats[split].values())
            for category, expected in (("images", image_count), ("centerlines", label_count), ("heatmaps", label_count)):
                found = sum(1 for entry in (root / "extractor" / category / split).glob("*.png") if entry.stat().st_size > 0)
                if found != expected:
                    raise ValueError(f"Found {found}/{expected} output files for {split}/{category}")
        (root / "manifest.json").write_text(json.dumps({
            "name": "calligen_handwriting_appearance_v1",
            "pilot": pilot,
            "source": "CASIA-OLHWDB 1.1",
            "source_url": "https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html",
            "selection_reference": "Make Me a Hanzi medians (selection only; all labels use recorded coordinates)",
            "group_definitions": {
                "regular": "same pen-down count as reference and per-stroke geometry/order check",
                "connected": "fewer pen-downs than reference, with more than half the reference count",
                "strongly_connected": "at most half the reference pen-down count",
            },
            "script_labels_available": False,
            "height": SIZE, "width": SIZE,
            "heatmap_sigma_px": 1.25,
            "centerline_convention": "0 foreground / 255 background",
            "heatmap_convention": "255 center (positive) / 0 background",
            "path_count": len(rows),
            "pair_count": sum(counts.values()),
            "split_group_counts": dict(stats),
            "appearance_counts": dict(appearances),
            "disjoint_fields": ["character", "writer_id"],
            "preview_anchors": sum(row["preview_anchor"] for row in rows),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        root.rename(destination)
    print("READY", destination, len(rows), sum(counts.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(args.paths)
    if args.preview:
        rows = [row for row in rows if row["preview_anchor"]]
    assemble(rows, args.destination, args.workers, args.preview)

