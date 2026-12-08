import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from zipfile import ZipFile

import cv2
import numpy as np

from handwriting_renderer_v1 import VARIANT_COUNT, centerline
from handwriting_paths_v1 import ANCHORS
from prepare_data import decode_pot_strokes, normalize, read_jsonl, read_pot_records
from run_extractor import Images

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("raw", type=Path)
parser.add_argument("preview", type=Path)
args = parser.parse_args()
root = args.dataset
paths = read_jsonl(root / "paths.jsonl")
pairs = read_jsonl(root / "extractor/pairs.jsonl")
stats = json.loads((root / "manifest.json").read_text())
by_id = {row["path_id"]: row for row in paths}
if len(paths) != len(by_id) or len(paths) != stats["path_count"] or len(pairs) != stats["pair_count"]:
    raise ValueError("Incomplete or duplicate manifest")
assert len({row["sample_id"] for row in pairs}) == len(pairs)
buckets, pair_index = defaultdict(list), defaultdict(list)
for row in paths:
    buckets[row["split"], row["handwriting_group"]].append(row)
assert len(buckets) == 9
for field in ("character", "writer_id"):
    split_by_id = {}
    for path in paths:
        assert split_by_id.setdefault(path[field], path["split"]) == path["split"]
for pair in pairs:
    path = by_id[pair["path_id"]]
    assert pair["split"] == path["split"] and pair["character"] == path["character"]
    assert pair["handwriting_group"] == path["handwriting_group"]
    pair_index[pair["path_id"]].append(pair)
for path in paths:
    variants = pair_index[path["path_id"]]
    assert len(variants) == VARIANT_COUNT[path["split"]]
    assert len({pair["heatmap"] for pair in variants}) == len({pair["centerline"] for pair in variants}) == 1
    assert len({pair["appearance"] for pair in variants}) == len(variants)

rng = random.Random(23074)
anchors = [row for row in paths if row["preview_anchor"]]
assert len(anchors) == len(ANCHORS)
assert Counter((row["split"], row["handwriting_group"]) for row in paths)["train", "regular"] == 4000
samples = anchors + [row for group in buckets.values() for row in rng.sample(group, 12)]
sampled_pairs = 0
archives = {}
try:
    for row in samples:
        archive_file, member, record = row["source_record"].split(":")
        if archive_file not in archives:
            archives[archive_file] = ZipFile(args.raw / archive_file)
        original = archives[archive_file].read(member)
        char, _, begin, end, count = next(v for v in read_pot_records(original) if v[1] == int(record))
        strokes = decode_pot_strokes(original, begin, end, count)
        assert char == row["character"] and row["pen_down_count"] == count
        assert [[list(point) for point in stroke] for stroke in strokes] == row["raw_xy"]
        assert normalize(strokes) == row["strokes_xy"]
        center = centerline(row["strokes_xy"])
        variants = pair_index[row["path_id"]]
        binary = cv2.imread(str(root / variants[0]["centerline"]), cv2.IMREAD_GRAYSCALE)
        assert binary.shape == (256, 256) and np.array_equal(binary, np.where(center, 0, 255))
        dataset = Images(root, variants, "image", True)
        for index, variant in enumerate(variants):
            image, heatmap = dataset[index]
            assert image.shape == heatmap.shape == (1, 256, 256)
            assert np.array_equal(heatmap.numpy()[0] == 255, center)
            assert image.numpy()[0][center].max() <= 182
            if row["preview_anchor"]:
                for key in ("heatmap", "centerline", "image"):
                    assert (root / variant[key]).read_bytes() == (args.preview / variant[key]).read_bytes()
            sampled_pairs += 1
finally:
    for archive in archives.values():
        archive.close()
print("RE-READ", len(samples), "original POT records and", sampled_pairs, "pairs through existing Images loader")
print("STATS", json.dumps(stats["split_group_counts"], ensure_ascii=False))
for split in ("train", "val", "test"):
    rows = [row for row in paths if row["split"] == split]
    print(split, "characters", len({row["character"] for row in rows}), "writers", len({row["writer_id"] for row in rows}))
print("VERIFIED")

