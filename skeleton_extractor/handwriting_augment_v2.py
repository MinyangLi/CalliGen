import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from handwriting_renderer_v1 import SCALE, SIZE, centerline, pixel_coordinates, save_png
from prepare_data import read_jsonl, stable_seed, write_jsonl

KINDS = ("slant", "local_deformation", "layout")
GROUPS = ("regular", "connected", "strongly_connected")
NEW_RENDER_COUNT = 400
AUGMENT_COUNT = 200
ORIGIN = (SIZE - 1) * 0.5
GRID = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE)), axis=-1).astype(np.float32)
WILD_PREVIEW = ("casia_1056_2067", "casia_1118_0460", "casia_1233_0898", "casia_1032_1899")


def resample(stroke, spacing=1.0):
    points = np.asarray(stroke, dtype=np.float32)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    stations = np.unique(np.r_[distance, np.linspace(0, distance[-1], 1 + int(np.ceil(distance[-1] / spacing)))])
    values = np.stack([np.interp(stations, distance, axis) for axis in points.T], axis=-1)
    return values, stations


def wild_image(paths, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((SIZE * SCALE, SIZE * SCALE), dtype=np.uint8)
    metrics = []
    for stroke in paths:
        points, distance = resample(stroke)
        base = rng.uniform(3.0, 6.0)
        length = distance[-1]
        period = rng.uniform(10.0, 24.0)
        if length >= 18:
            period = min(period, length / 2.1)
        phase, fast_phase = rng.uniform(0.0, 2 * np.pi, size=2)
        envelope = 1 + rng.uniform(0.65, 0.99) * np.sin(2 * np.pi * distance / period + phase)
        envelope += rng.uniform(0.17, 0.38) * np.sin(2 * np.pi * distance / (period * 0.43) + fast_phase)
        radii = np.clip(base * envelope, 0.85, 12.0)
        if length >= 18:
            metrics.append({"length_px": round(float(length), 2), "cycles": round(float(length / period), 2),
                            "min_width_px": round(float(2 * radii.min()), 2), "max_width_px": round(float(2 * radii.max()), 2)})
        for center, radius in zip(pixel_coordinates(points), np.rint(radii * SCALE).astype(np.int32)):
            cv2.circle(mask, tuple(center), int(radius), 255, -1)
    coverage = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    geometry = centerline(paths)
    opacity = coverage * rng.uniform(0.83, 0.98)
    opacity[geometry] = np.maximum(opacity[geometry], 0.35)
    image = np.rint(255 * (1 - opacity)).astype(np.uint8)
    assert metrics and any(s["max_width_px"] > 2 * s["min_width_px"] and s["cycles"] >= 2 for s in metrics)
    assert image[geometry].max() <= 166
    return image, metrics


@dataclass
class Geometry:
    kind: str
    matrix: np.ndarray
    offset: np.ndarray
    amplitude: np.ndarray
    spatial_frequency: np.ndarray
    phase: np.ndarray

    def displacement(self, points):
        x, y = points[..., 0], points[..., 1]
        freq_x, freq_y = self.spatial_frequency
        p0, p1, p2, p3 = self.phase
        dx = self.amplitude[0] * np.sin(y * freq_y + p0) * np.cos(x * freq_x * 0.64 + p1)
        dy = self.amplitude[1] * np.sin(x * freq_x + p2) * np.cos(y * freq_y * 0.64 + p3)
        return np.stack((dx, dy), axis=-1)

    def forward(self, points):
        result = (points - ORIGIN) @ self.matrix.T + ORIGIN + self.offset
        if self.kind == "local_deformation":
            result += self.displacement(points)
        return result

    def inverse_grid(self):
        inverse = np.linalg.inv(self.matrix).T
        translated = GRID - ORIGIN - self.offset
        points = translated @ inverse + ORIGIN
        if self.kind == "local_deformation":
            for _ in range(10):
                points = (translated - self.displacement(points)) @ inverse + ORIGIN
        assert np.abs(self.forward(points[::16, ::16]) - GRID[::16, ::16]).max() < 0.07
        return points.astype(np.float32)

    def info(self):
        return {
            "type": self.kind,
            "matrix": self.matrix.tolist(),
            "offset_xy": self.offset.tolist(),
            "origin_xy": [ORIGIN, ORIGIN],
            "amplitude_xy": self.amplitude.tolist(),
            "spatial_frequency_xy": self.spatial_frequency.tolist(),
            "phase": self.phase.tolist(),
        }


def make_geometry(image, kind, seed):
    rng = np.random.default_rng(seed)
    matrix = np.eye(2, dtype=np.float32)
    offset = np.zeros(2, np.float32)
    amplitude = np.zeros(2, np.float32)
    frequency = np.zeros(2, np.float32)
    phase = np.zeros(4, np.float32)
    if kind == "slant":
        matrix[0, 1] = rng.choice([-1, 1]) * rng.uniform(0.16, 0.29)
    elif kind == "local_deformation":
        amplitude[:] = rng.uniform(4.0, 9.0, 2)
        frequency[:] = 2 * np.pi / rng.uniform(125.0, 180.0, 2)
        phase[:] = rng.uniform(0.0, 2 * np.pi, 4)
    else:
        matrix[0, 0], matrix[1, 1] = rng.uniform(0.73, 0.92, 2)
        offset[:] = rng.choice([-1, 1], 2) * rng.uniform(12.0, 25.0, 2)
    yy, xx = np.nonzero(image < 225)
    corners = np.array([(x, y) for x in (xx.min(), xx.max()) for y in (yy.min(), yy.max())])
    bounds = (corners - ORIGIN) @ matrix.T
    lower = bounds.min(axis=0) - amplitude
    upper = bounds.max(axis=0) + amplitude
    fit = min(1.0, (SIZE - 13) / max(upper - lower))
    matrix *= fit
    amplitude *= fit
    offset = np.clip(offset, 5 - ORIGIN - lower * fit, SIZE - 6 - ORIGIN - upper * fit).astype(np.float32)
    return Geometry(kind, matrix, offset, amplitude, frequency, phase)


def transform_pair(image, paths, kind, seed):
    geometry = make_geometry(image, kind, seed)
    inverse = geometry.inverse_grid()
    warped_image = cv2.remap(image, inverse, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    warped_paths = [
        np.rint(geometry.forward(resample(stroke, 1.3)[0] if kind == "local_deformation" else np.asarray(stroke)))
        .astype(np.int32).tolist()
        for stroke in paths
    ]
    for stroke in warped_paths:
        assert all(2 <= x < SIZE - 2 and 2 <= y < SIZE - 2 for x, y in stroke), (kind, seed, stroke)
    mask = centerline(warped_paths)
    nearby = cv2.erode(warped_image, np.ones((3, 3), np.uint8))
    direct = float((warped_image[mask] <= 208).mean())
    if not mask.any() or nearby[mask].max() > 204 or direct < 0.96:
        raise ValueError(f"Augmented pair alignment {kind} seed {seed}: {direct}")
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    heatmap = np.rint(255 * np.exp(-0.5 * (dist / 1.25) ** 2)).astype(np.uint8)
    assert np.array_equal(heatmap == 255, mask)
    return warped_image, np.where(mask, 0, 255).astype(np.uint8), heatmap, warped_paths, geometry.info(), direct


def render_additions(job):
    path, baseline, root, kind, warp_wild = job
    name = path["path_id"]
    layout = Path("extractor/images/train")
    original_tracks = path["strokes_xy"]
    wild_id = f"{name}_oscillating_width"
    seed = stable_seed(f"handwriting_v2/{wild_id}")
    image, measurements = wild_image(original_tracks, seed)
    wild = {
        "sample_id": wild_id, "path_id": name, "character": path["character"], "writer_id": path["writer_id"],
        "source": path["source"], "handwriting_group": path["handwriting_group"], "split": "train", "render_seed": seed,
        "image": str(layout / f"{wild_id}.png"), "heatmap": baseline["heatmap"], "centerline": baseline["centerline"],
        "appearance": "oscillating_width", "oscillating_strokes": measurements,
    }
    save_png(root / wild["image"], image)
    if not kind:
        return wild, None, None
    source = wild if warp_wild else baseline
    source_image = image if warp_wild else cv2.imread(str(root / source["image"]), cv2.IMREAD_GRAYSCALE)
    aug_id = f"{name}_{kind}"
    seed = stable_seed(f"handwriting_v2/{aug_id}")
    result, label, heatmap, strokes, geometry, direct = transform_pair(source_image, original_tracks, kind, seed)
    augmented = {
        "sample_id": aug_id, "path_id": aug_id, "parent_path_id": name, "parent_sample_id": source["sample_id"],
        "character": path["character"], "writer_id": path["writer_id"], "source": path["source"],
        "handwriting_group": path["handwriting_group"], "split": "train", "render_seed": seed,
        "image": str(layout / f"{aug_id}.png"),
        "heatmap": f"extractor/heatmaps/train/{aug_id}.png",
        "centerline": f"extractor/centerlines/train/{aug_id}.png",
        "appearance": source["appearance"], "augmentation": geometry, "alignment_at_centerline": round(direct, 6),
    }
    for key, pixels in (("image", result), ("heatmap", heatmap), ("centerline", label)):
        save_png(root / augmented[key], pixels)
    aug_path = {
        key: value for key, value in path.items() if key not in {"screening_distance", "preview_anchor", "strokes_xy"}
    }
    aug_path.update({"path_id": aug_id, "strokes_xy": strokes, "parent_path_id": name,
                     "augmentation": geometry, "preview_anchor": False})
    return wild, augmented, aug_path


def training_jobs(paths, baselines, root):
    for gi, group in enumerate(GROUPS):
        rows = [row for row in paths if row["split"] == "train" and row["handwriting_group"] == group]
        rows.sort(key=lambda row: (not row["preview_anchor"], stable_seed(f"handwriting_v2/pick/{row['path_id']}")))
        for i, row in enumerate(rows[:NEW_RENDER_COUNT]):
            kind = KINDS[(i + gi) % len(KINDS)] if i < AUGMENT_COUNT else None
            warp_wild = i % 2 == 0
            yield row, baselines[row["path_id"]], root, kind, warp_wild


def assemble(base, destination, workers, preview_bundle):
    if destination.exists():
        raise FileExistsError(destination)
    paths = read_jsonl(base / "paths.jsonl")
    pairs = read_jsonl(base / "extractor/pairs.jsonl")
    baselines = {row["path_id"]: row for row in pairs if row["split"] == "train" and row["appearance"] == "round_ink"}
    stats = json.loads((base / "manifest.json").read_text())
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as folder:
        root = Path(folder)
        (root / "extractor").mkdir()
        for category in ("images", "heatmaps", "centerlines"):
            shutil.copytree(base / "extractor" / category, root / "extractor" / category, copy_function=os.link)
        print("BASE FILES LINKED", len(paths), len(pairs), flush=True)
        extra_pairs, extra_paths = [], []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = training_jobs(paths, baselines, root)
            for index, (wild, aug, aug_path) in enumerate(pool.map(render_additions, jobs, chunksize=5), 1):
                extra_pairs.append(wild)
                if aug:
                    extra_pairs.append(aug)
                    extra_paths.append(aug_path)
                if index % 300 == 0:
                    print("ADDITIONAL RENDERINGS", index, flush=True)
        geometric_counts = Counter(row["augmentation"]["type"] for row in extra_pairs if "augmentation" in row)
        wild_count = sum("augmentation" not in row for row in extra_pairs)
        assert geometric_counts == dict.fromkeys(KINDS, AUGMENT_COUNT)
        assert wild_count == len(GROUPS) * NEW_RENDER_COUNT and len(extra_paths) == sum(geometric_counts.values())
        for row in extra_pairs:
            assert row["split"] == "train"
            grp = stats["split_group_counts"]["train"][row["handwriting_group"]]
            grp["pairs"] += 1
            grp["paths"] += int("augmentation" in row)
            stats["appearance_counts"][row["appearance"]] = stats["appearance_counts"].get(row["appearance"], 0) + 1
        stats.update({
            "name": "calligen_handwriting_appearance_v2",
            "path_count": len(paths) + len(extra_paths),
            "human_path_count": len(paths),
            "pair_count": len(pairs) + len(extra_pairs),
            "additional_training_pairs": {"oscillating_width": wild_count, **geometric_counts},
            "geometric_pairs_using_oscillating_width": sum(
                row["appearance"] == "oscillating_width" and "augmentation" in row for row in extra_pairs
            ),
        })
        assert len({row["sample_id"] for row in pairs + extra_pairs}) == len(pairs) + len(extra_pairs)
        assert len({row["path_id"] for row in paths + extra_paths}) == len(paths) + len(extra_paths)
        write_jsonl(root / "extractor/pairs.jsonl", pairs + extra_pairs)
        write_jsonl(root / "paths.jsonl", paths + extra_paths)
        (root / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        check(base, root, paths, pairs, extra_pairs, extra_paths)
        make_preview(root, baselines, pairs, extra_pairs, preview_bundle)
        root.rename(destination)
    print("READY", destination, stats["pair_count"], stats["additional_training_pairs"], flush=True)


def check(base, root, paths, pairs, extra_pairs, extra_paths):
    from run_extractor import Images

    for split in ("val", "test"):
        for category in ("images", "heatmaps", "centerlines"):
            for path in (base / "extractor" / category / split).glob("*.png"):
                check_path = root / path.relative_to(base)
                assert path.stat().st_ino == check_path.stat().st_ino
    augmented = {row["path_id"]: row for row in extra_paths}
    parent = {row["path_id"]: row for row in paths}
    original_pairs = {row["sample_id"]: row for row in pairs}
    for row in extra_pairs:
        original_pairs[row["sample_id"]] = row
    dataset = Images(root, extra_pairs, "image", True)
    for i, row in enumerate(extra_pairs):
        observed, heatmap = dataset[i]
        label = cv2.imread(str(root / row["centerline"]), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(heatmap.numpy()[0] == 255, label == 0)
        if "augmentation" not in row:
            assert observed.numpy()[0][label == 0].max() <= 166
            assert os.stat(root / row["heatmap"]).st_ino == os.stat(base / row["heatmap"]).st_ino
            continue
        transformed = augmented[row["path_id"]]
        upstream = original_pairs[row["parent_sample_id"]]
        assert parent[row["parent_path_id"]]["split"] == upstream["split"] == "train"
        source = cv2.imread(str(root / upstream["image"]), cv2.IMREAD_GRAYSCALE)
        expected, _, _, skeleton, _, alignment = transform_pair(
            source, parent[row["parent_path_id"]]["strokes_xy"], row["augmentation"]["type"], row["render_seed"]
        )
        assert np.array_equal(expected, observed.numpy()[0]) and skeleton == transformed["strokes_xy"]
        assert np.array_equal(centerline(skeleton), label == 0)
        assert alignment >= 0.96
    print("VERIFIED", len(extra_pairs), "new pairs via existing extractor loader", flush=True)


def make_preview(root, baselines, original, extra, preview_bundle):
    import tarfile
    import io
    by_id = {row["sample_id"]: row for row in original + extra}
    chosen = []
    for path_id in WILD_PREVIEW:
        chosen.append((baselines[path_id], by_id[path_id + "_oscillating_width"]))
    for kind in KINDS:
        matching = [row for row in extra if row.get("augmentation", {}).get("type") == kind
                    and row.get("parent_path_id") in WILD_PREVIEW]
        if not matching:
            matching = [row for row in extra if row.get("augmentation", {}).get("type") == kind]
        row = matching[0]
        chosen.append((by_id[row["parent_sample_id"]], row))
    with tarfile.open(preview_bundle, "w:gz") as output:
        for before, after in chosen:
            for row in (before, after):
                for key in ("image", "centerline"):
                    output.add(root / row[key], arcname=row[key])
        manifest = json.dumps(chosen, ensure_ascii=False).encode()
        file = tarfile.TarInfo("preview.json")
        file.size = len(manifest)
        output.addfile(file, io.BytesIO(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--preview-bundle", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    assemble(args.base, args.destination, args.workers, args.preview_bundle)

