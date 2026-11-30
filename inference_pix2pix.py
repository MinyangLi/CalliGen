#!/usr/bin/env python3
"""Generate a PNG with the same preprocessing and model loader as the web API."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from calligen.imaging import prepare_input, tensor_image
from calligen.inference import ModelRunner


def load_image_as_tensor(path, size=512):
    with Image.open(path) as image:
        return prepare_input(image, size)


tensor_to_image = tensor_image


def run_inference(ckpt_path, input_image, output_path, img_size=None, ngf=None, device=None):
    torch.set_num_threads(4)
    runner = ModelRunner(ckpt_path, device=device, size=img_size, ngf=ngf)
    with Image.open(input_image) as image:
        result = runner.generate(image)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"Saved generated image to {output_path} using {runner.device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--ngf", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run_inference(args.ckpt, args.input, args.out, args.size, args.ngf, args.device)
