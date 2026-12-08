"""Extract a 256 x 256 centerline mask from a single glyph image."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from run_extractor import CenterlineUNet


@torch.inference_mode()
def predict(image_path, output_path, weights, device):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = CenterlineUNet()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white")
        paper.alpha_composite(rgba)
        gray = ImageOps.pad(paper.convert("L"), (256, 256), Image.Resampling.LANCZOS, color=255)
    image = torch.from_numpy(np.array(gray)).to(device=device, dtype=torch.float32)
    probability = model((1 - image / 255)[None, None]).sigmoid()[0, 0]
    white_background = probability < checkpoint["threshold"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(white_background.cpu().numpy().astype(np.uint8) * 255).save(output_path, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="output PNG")
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("best.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    predict(args.image, args.output, args.weights, args.device)
