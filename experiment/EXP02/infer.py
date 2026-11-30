#!/usr/bin/env python3
"""Generate with an explicit EXP02 arm; default is the consistency model."""
import argparse
from pathlib import Path

from common import ARMS, HERE, checkpoint_path, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "resolved_config.json")
    parser.add_argument("--arm", choices=ARMS, default="consistency")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--print-checkpoint", action="store_true")
    args = parser.parse_args()
    checkpoint = checkpoint_path(load_config(args.config), args.arm)
    if args.print_checkpoint:
        print(checkpoint)
        return
    if args.input is None or args.output is None:
        parser.error("input and output paths are required")
    from PIL import Image
    from calligen.inference import ModelRunner
    runner = ModelRunner(checkpoint, device=args.device)
    with Image.open(args.input) as image:
        result = runner.generate(image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
