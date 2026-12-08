import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import struct
from zipfile import ZipFile

import cv2
import numpy as np

from prepare_data import decode_pot_strokes, is_hanzi, normalize, stable_seed, write_jsonl

GROUPS = ("regular", "connected", "strongly_connected")
QUOTAS = {"train": 4000, "val": 400, "test": 600}
ANCHORS = {
    (1056, 2067): ("木", "regular"), (1056, 550): ("川", "regular"),
    (1118, 460): ("王", "regular"), (1204, 1920): ("心", "regular"),
    (1109, 1214): ("正", "regular"), (1030, 359): ("田", "regular"),
    (1112, 2052): ("书", "strongly_connected"), (1233, 898): ("风", "connected"),
    (1041, 1389): ("学", "strongly_connected"), (1020, 1323): ("心", "strongly_connected"),
    (1207, 831): ("水", "strongly_connected"), (1032, 1899): ("道", "strongly_connected"),
}
HEADER = struct.Struct("<HIH")
SIDE = 64


def choose_splits(values, forced, ratios):
    ordered = sorted(set(values) - forced, key=lambda value: (stable_seed(str(value)), value))
    val_count, test_count = (round(len(values) * proportion) for proportion in ratios)
    return {
        **dict.fromkeys(ordered[:val_count], "val"),
        **dict.fromkeys(ordered[val_count:val_count + test_count], "test"),
        **dict.fromkeys(ordered[val_count + test_count:], "train"),
        **dict.fromkeys(forced, "train"),
    }


def sample_curve(points):
    path = np.asarray(points, dtype=np.float32)
    distance = np.insert(np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)), 0, 0)
    stations = np.linspace(0, distance[-1], 14)
    return np.column_stack([np.interp(stations, distance, axis) for axis in path.T])


def center_mask(paths):
    center = np.zeros((SIDE, SIDE), np.uint8)
    for stroke in paths:
        points = np.rint(np.asarray(stroke) * ((SIDE - 1) / 255)).astype(np.int32)
        if len(points) == 1:
            x, y = points[0]
            center[y, x] = 1
        else:
            cv2.polylines(center, [points], False, 1, 1)
    return center


def distance_map(center):
    return cv2.distanceTransform(1 - center, cv2.DIST_L2, cv2.DIST_MASK_3)


def reference_table(data_root):
    result = {}
    for line in (data_root / "raw/make_me_a_hanzi/graphics.txt").open(encoding="utf-8"):
        row = json.loads(line)
        char = row["character"]
        if not is_hanzi(char) or not row["medians"]:
            continue
        try:
            tag = int.from_bytes(char.encode("gb2312"), "big")
        except UnicodeEncodeError:
            continue
        if tag >> 8 > 0xd7:  # OLHWDB 1.1 contains the level-one GB2312 character set.
            continue
        paths = normalize(row["medians"], y_up=True)
        center = center_mask(paths)
        result[tag] = (char, len(paths), np.stack([sample_curve(s) for s in paths]), center != 0, distance_map(center))
    return result


def quality(paths, reference, group):
    _, _, curves, mask, distances = reference
    observed = center_mask(paths)
    unique_pixels = observed != 0
    if int(unique_pixels.sum()) < 17:
        return None
    path_distance = float(distances[unique_pixels].mean() + 0.7 * distance_map(observed)[mask].mean())
    if group == "regular":
        if path_distance > 8.5:
            return None
        current = np.stack([sample_curve(stroke) for stroke in paths])
        pairwise = np.linalg.norm(current[:, None] - curves[None], axis=-1).mean(axis=-1)
        error = pairwise.diagonal()
        if not np.array_equal(pairwise.argmin(axis=1), np.arange(len(paths))):
            return None
        if error.mean() > 34 or error.max() > 59:
            return None
        return float(path_distance + error.mean() / 12)
    limit = 11.5 if group == "connected" else 13.0
    if path_distance <= limit:
        return path_distance
    return None


def records(raw, tag_to_char):
    offset, index = 0, 0
    while offset < len(raw):
        size, tag, count = HEADER.unpack_from(raw, offset)
        end = offset + size
        if size < 16 or size % 4 or end > len(raw):
            raise ValueError(f"Invalid POT record at {offset}")
        if tag in tag_to_char:
            yield tag, index, offset + HEADER.size, end, count
        offset, index = end, index + 1


def classify(count, ref_count):
    if count == ref_count and ref_count >= 3:
        return "regular"
    if 0 < count < ref_count and ref_count >= 4:
        return "strongly_connected" if count * 2 <= ref_count else "connected"
    return None


def make_row(raw, writer, archive_name, member, reference, candidate, split, group, anchor):
    tag, index, begin, end, count = candidate
    template = reference[tag]
    strokes = decode_pot_strokes(raw, begin, end, count)
    paths = normalize(strokes)
    score = quality(paths, template, group)
    if score is None and not anchor:
        return None
    return {
        "path_id": f"casia_{writer}_{index:04d}",
        "character": template[0],
        "source": "casia_olhwdb_1_1",
        "source_record": f"{archive_name}:{member}:{index}",
        "writer_id": writer,
        "split": split,
        "handwriting_group": group,
        "script_label": None,
        "pen_down_count": count,
        "reference_stroke_count": template[1],
        "screening_distance": round(score, 4) if score is not None else None,
        "preview_anchor": anchor,
        "raw_xy": strokes,
        "strokes_xy": paths,
    }


def add_writer(pool, archive, member, writer, split, char_split, template, writer_target):
    raw = archive.read(member)
    per_group = defaultdict(list)
    for entry in records(raw, template):
        tag, index, _, _, count = entry
        char, ref_count, *_ = template[tag]
        if char_split[char] != split:
            continue
        anchor = ANCHORS.get((writer, index))
        group = anchor[1] if anchor else classify(count, ref_count)
        if group:
            per_group[group].append((entry, bool(anchor)))
    rng = random.Random(stable_seed(f"casia_writer_{writer}"))
    for group, candidates in per_group.items():
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: not item[1])
        accepted = []
        for candidate, anchor in candidates:
            row = make_row(raw, writer, Path(archive.filename).name, member, template, candidate, split, group, anchor)
            if row is not None:
                accepted.append(row)
            if len(accepted) >= writer_target:
                break
        pool[split, group][writer] = accepted


def balance(by_writer, quota):
    result = []
    character_counts = Counter()
    for writer, rows in by_writer.items():
        for row in rows:
            if row["preview_anchor"]:
                character_counts[row["character"]] += 1
                result.append(row)
        by_writer[writer] = [row for row in rows if not row["preview_anchor"]]
    writer_order = sorted(by_writer, key=lambda writer: stable_seed(f"writer_{writer}"))
    while len(result) < quota:
        added = 0
        for writer in writer_order:
            pool = by_writer[writer]
            if not pool:
                continue
            index = min(range(len(pool)), key=lambda i: (
                character_counts[pool[i]["character"]], pool[i]["screening_distance"], pool[i]["path_id"]
            ))
            row = pool.pop(index)
            result.append(row)
            character_counts[row["character"]] += 1
            added += 1
            if len(result) == quota:
                return result
        if not added:
            raise ValueError(f"Only {len(result)} screened paths available for quota {quota}")
    return result


def select(data_root, output):
    template = reference_table(data_root)
    char_split = choose_splits({row[0] for row in template.values()}, {item[0] for item in ANCHORS.values()}, (0.10, 0.10))
    archives = data_root / "raw/casia_olhwdb_1_1"
    pool = defaultdict(dict)
    forced_writers = {writer for writer, index in ANCHORS}
    for part in ("Train", "Test"):
        with ZipFile(archives / f"Pot1.1{part}.zip") as archive:
            members = {int(Path(member).stem): member for member in archive.namelist() if member.lower().endswith(".pot")}
            writer_split = choose_splits(set(members), forced_writers, (0.12, 0)) if part == "Train" else dict.fromkeys(members, "test")
            counts = Counter(writer_split.values())
            for number, (writer, member) in enumerate(sorted(members.items()), 1):
                split = writer_split[writer]
                limit = round(QUOTAS[split] * 4.0 / counts[split]) + 4
                add_writer(pool, archive, member, writer, split, char_split, template, limit)
                if number % 30 == 0 or number == len(members):
                    print(f"{part} writers {number}/{len(members)}", flush=True)
    rows = []
    for split, requested in QUOTAS.items():
        available = min(sum(map(len, pool[split, group].values())) for group in GROUPS)
        if split == "train" and available < requested or split != "train" and available < 80:
            raise ValueError(f"Too few qualified paths for {split}: {available}")
        quota = min(requested, available)
        print(split, "balanced quota per group", quota, flush=True)
        for group in GROUPS:
            by_writer = pool[split, group]
            print(split, group, "candidate pool", sum(map(len, by_writer.values())), flush=True)
            rows.extend(balance(by_writer, quota))
    expected = {(writer, index): data for (writer, index), data in ANCHORS.items()}
    actual = {(row["writer_id"], int(row["source_record"].rsplit(":", 1)[1])): (row["character"], row["handwriting_group"])
              for row in rows if row["preview_anchor"]}
    if expected != actual:
        raise ValueError(f"Missing or incorrect preview samples: {expected.items() - actual.items()}")
    if len(rows) != len({row["path_id"] for row in rows}):
        raise ValueError("Duplicate sources")
    stage = output.with_suffix(".tmp")
    write_jsonl(stage, rows)
    stage.replace(output)
    print("SELECTED", len(rows), output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args.data_root, args.output)

