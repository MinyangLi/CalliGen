import json
from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset, Sampler

from .imaging import image_tensor, white_grayscale


class PairedFontDataset(Dataset):
    def __init__(self, real_dir=None, sk_dir=None, img_size=512, *, data_dir=None,
                 split="train", augment=False, seed=42):
        self.size, self.augment = img_size, augment
        self.pairs = []
        if data_dir:
            root = Path(data_dir)
            manifest = json.loads((root / "manifest.json").read_text())
            if manifest["size"] != img_size or manifest["kernel_size"] != 3:
                raise ValueError("Dataset preprocessing differs from training configuration")
            self.pairs = [(root / row["source"], root / row["target"])
                          for row in manifest["samples"] if row["split"] == split]
        else:
            skeletons = Path(sk_dir)
            for target in sorted(Path(real_dir).iterdir()):
                if target.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                candidates = [skeletons / f"{target.stem}{suffix}.png"
                              for suffix in ("_dilated_k3", "_skeleton_dilated_k3")]
                source = next((p for p in candidates if p.is_file()), None)
                if source is None:
                    raise FileNotFoundError(f"Missing skeleton for {target}")
                self.pairs.append((source, target))
            random.Random(seed).shuffle(self.pairs)
            boundary = max(1, int(len(self.pairs) * .9))
            self.pairs = self.pairs[:boundary] if split == "train" else self.pairs[boundary:]
        if not self.pairs:
            raise ValueError(f"No paired images in {split} dataset")
        for pair in self.pairs:
            if not all(path.is_file() for path in pair):
                raise FileNotFoundError(f"Missing pair: {pair}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        source, target = self.pairs[index]
        with Image.open(source) as image:
            a = white_grayscale(image, self.size)
        with Image.open(target) as image:
            b = white_grayscale(image, self.size)
        if self.augment:
            angle = random.uniform(-5, 5)
            translate = (random.randint(-12, 12), random.randint(-12, 12))
            a = a.rotate(angle, Image.Resampling.BILINEAR, translate=translate, fillcolor=255)
            b = b.rotate(angle, Image.Resampling.BILINEAR, translate=translate, fillcolor=255)
        return {"A": image_tensor(a), "B": image_tensor(b), "name": target.stem}


class DistributedEvalSampler(Sampler):
    """Shard without duplicating samples to pad the final validation batch."""
    def __init__(self, dataset, rank=0, world_size=1):
        self.indices = list(range(rank, len(dataset), world_size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)
