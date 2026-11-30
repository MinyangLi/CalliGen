from pathlib import Path
import hashlib

import torch

from .imaging import prepare_input, tensor_image, PREPROCESS
from .models import ResnetGenerator


class ModelRunner:
    def __init__(self, checkpoint, device=None, size=None, ngf=None):
        self.path = Path(checkpoint)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        # Hash and load the same open inode if training atomically replaces best.pt.
        with self.path.open("rb") as file:
            self.sha256 = hashlib.file_digest(file, "sha256").hexdigest()
            file.seek(0)
            ckpt = torch.load(file, map_location="cpu", weights_only=True)
        self.model_type = ckpt.get("model_type", "resnet_gan")
        config = ckpt.get("model_config", {"in_channels": 3, "out_channels": 3,
                                            "ngf": ngf or 64, "n_blocks": 9})
        if ngf is not None and config.get("ngf") != ngf:
            raise ValueError("--ngf differs from checkpoint metadata")
        self.preprocess = ckpt.get("preprocess", PREPROCESS)
        self.size = size or self.preprocess["size"]
        if self.size < 32 or self.size % 4:
            raise ValueError("Image size must be >=32 and divisible by 4")
        self.style = ckpt.get("style", {"id": "wenkai", "name": "霞鹜文楷", "description": "文楷笔画风格"})
        self.metric = ckpt.get("metric")
        self.step = ckpt.get("step")
        if self.model_type == "cfm_pixel_unet":
            from experiment.EXP01.fm import build_model
            if size is not None and size != self.preprocess["size"]:
                raise ValueError("FM inference resolution must match its checkpoint")
            self.sampling = ckpt["sampling"]
            self.model = build_model(config)
            self.model.load_state_dict(ckpt["model"])
        elif self.model_type == "resnet_gan":
            self.model = ResnetGenerator(**config)
            self.model.load_state_dict(ckpt["G"])
        else:
            raise ValueError(f"Unknown checkpoint model_type: {self.model_type}")
        self.model.to(self.device).eval().requires_grad_(False)
        del ckpt

    @torch.inference_mode()
    def predict_tensor(self, inputs):
        inputs = inputs.to(self.device)
        if self.model_type == "cfm_pixel_unet":
            from experiment.EXP01.fm import sample
            condition = inputs.mean(1, keepdim=True)
            result = sample(self.model, condition, steps=self.sampling["steps"],
                            seed=self.sampling["seed"], namespace="interactive",
                            time_scale=self.sampling["time_scale"])
            return result.repeat(1, 3, 1, 1)
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast("cuda", dtype=dtype):
                return self.model(inputs).float()
        return self.model(inputs)

    def generate(self, image):
        inputs = prepare_input(image, self.size, self.preprocess.get("kernel_size", 3))
        return tensor_image(self.predict_tensor(inputs))
