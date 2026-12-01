#!/usr/bin/env python3
"""Generate with the same single-student runner used by HTTP."""
import argparse
from pathlib import Path
from PIL import Image
from common import ARMS, STYLES, checkpoint_path, load_config
from calligen.inference import ModelRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--style', choices=STYLES, default='wenkai')
    parser.add_argument('--arm', choices=ARMS, default='mopd')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    runner = ModelRunner(checkpoint_path(load_config(args.config), args.arm), device=args.device)
    with Image.open(args.input) as image:
        result = runner.generate(image, style=args.style)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == '__main__':
    main()
