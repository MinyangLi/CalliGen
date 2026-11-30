#!/usr/bin/env python3
"""Generate a PNG with the selected FM checkpoint; no centerline neural inference."""
import argparse
from pathlib import Path
import sys

from PIL import Image
from fm import REPO, load_config

sys.path.insert(0, str(REPO))
from calligen.inference import ModelRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = args.checkpoint or Path(config["data_root"]) / "checkpoints/best.pt"
    runner = ModelRunner(checkpoint, device=args.device)
    if runner.model_type != "cfm_pixel_unet":
        raise ValueError("EXP01 requires a Flow Matching checkpoint")
    with Image.open(args.input) as image:
        result = runner.generate(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(f"Saved {args.output}; checkpoint SHA256={runner.sha256}")


if __name__ == "__main__":
    main()
