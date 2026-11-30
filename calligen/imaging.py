"""Shared bitmap -> skeleton preprocessing for data, CLI and HTTP inference."""
import numpy as np
import torch
from PIL import Image, ImageOps

from generate_data import make_skeleton_from_bitmap, dilate_mask_to_black_strokes

PREPROCESS = {"size": 512, "kernel_size": 3, "threshold": 128, "normalization": "[-1,1]"}


def white_grayscale(image, size=512):
    image = ImageOps.exif_transpose(image)
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    return ImageOps.pad(white.convert("L"), (size, size), Image.Resampling.LANCZOS, color=255)


def skeleton_bitmap(image, size=512, kernel_size=3):
    gray = np.asarray(white_grayscale(image, size))
    return Image.fromarray(dilate_mask_to_black_strokes(make_skeleton_from_bitmap(gray), kernel_size))


def image_tensor(image):
    array = np.array(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def prepare_input(image, size=512, kernel_size=3):
    return image_tensor(skeleton_bitmap(image, size, kernel_size)).unsqueeze(0)


def tensor_image(tensor):
    if tensor.ndim == 4:
        tensor = tensor[0]
    array = ((tensor.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(array.permute(1, 2, 0).numpy())
