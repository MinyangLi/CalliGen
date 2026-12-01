from pathlib import Path
import hashlib

import torch

from .imaging import prepare_input, tensor_image, PREPROCESS
from .models import ResnetGenerator
from .multistyle import MODEL_TYPE as MULTISTYLE_MODEL_TYPE, STYLE_TO_INDEX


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
        if self.model_type == MULTISTYLE_MODEL_TYPE:
            self._load_styles(ckpt)
        else:
            self.styles = [self.style]
            self.default_style = self.style["id"]
            self.style_to_index = {self.default_style: 0}
        self._style_aliases = {}
        for style in self.styles:
            for alias in (style["id"], style["name"]):
                if alias in self._style_aliases and self._style_aliases[alias] != style["id"]:
                    raise ValueError("Ambiguous style names in checkpoint")
                self._style_aliases[alias] = style["id"]
        self.metric = ckpt.get("metric")
        self.step = ckpt.get("step")
        if self.model_type in {"cfm_pixel_unet", MULTISTYLE_MODEL_TYPE}:
            if self.model_type == MULTISTYLE_MODEL_TYPE:
                from .multistyle import build_model
            else:
                from experiment.EXP01.fm import build_model
            if size is not None and size != self.preprocess["size"]:
                raise ValueError("FM inference resolution must match its checkpoint")
            self.sampling = ckpt["sampling"]
            if self.sampling.get("method") != "euler":
                raise ValueError("FM inference requires Euler sampling")
            self.model = build_model(config)
            self.model.load_state_dict(ckpt["model"])
        elif self.model_type == "resnet_gan":
            self.model = ResnetGenerator(**config)
            self.model.load_state_dict(ckpt["G"])
        else:
            raise ValueError(f"Unknown checkpoint model_type: {self.model_type}")
        self.model.to(self.device).eval().requires_grad_(False)
        del ckpt

    def _load_styles(self, ckpt):
        styles = ckpt.get("styles")
        mapping = ckpt.get("style_to_index")
        if (not isinstance(mapping, dict) or mapping != STYLE_TO_INDEX
                or any(type(value) is not int for value in mapping.values())):
            raise ValueError("Multistyle checkpoint has an invalid style_to_index mapping")
        if not isinstance(styles, list) or len(styles) != len(mapping):
            raise ValueError("Multistyle checkpoint must describe all three styles")
        if any(not isinstance(style, dict) or not isinstance(style.get("id"), str)
               or not isinstance(style.get("name"), str) or not style["name"] for style in styles):
            raise ValueError("Invalid style metadata in checkpoint")
        if {style["id"] for style in styles} != set(mapping):
            raise ValueError("Checkpoint styles do not match style_to_index")
        self.default_style = ckpt.get("default_style", "wenkai")
        if self.default_style not in mapping:
            raise ValueError("Checkpoint default_style is unavailable")
        self.style_to_index = dict(mapping)
        self.styles = sorted(styles, key=lambda style: mapping[style["id"]])
        self.style = next(style for style in self.styles if style["id"] == self.default_style)

    def resolve_style(self, style=None):
        """Return a canonical ID without changing state shared by requests."""
        if style is None:
            return self.default_style
        if not isinstance(style, str) or style not in self._style_aliases:
            raise ValueError("此风格尚未训练，请选择可用风格")
        return self._style_aliases[style]

    @torch.inference_mode()
    def predict_tensor(self, inputs, style=None):
        style = self.resolve_style(style)
        inputs = inputs.to(self.device)
        if self.model_type in {"cfm_pixel_unet", MULTISTYLE_MODEL_TYPE}:
            kwargs = {}
            if self.model_type == MULTISTYLE_MODEL_TYPE:
                from .multistyle import sample
                kwargs["style_ids"] = self.style_to_index[style]
            else:
                from experiment.EXP01.fm import sample
            condition = inputs.mean(1, keepdim=True)
            result = sample(self.model, condition, steps=self.sampling["steps"],
                            seed=self.sampling["seed"], namespace="interactive",
                            time_scale=self.sampling["time_scale"], **kwargs)
            return result.repeat(1, 3, 1, 1)
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast("cuda", dtype=dtype):
                return self.model(inputs).float()
        return self.model(inputs)

    def generate(self, image, style=None):
        inputs = prepare_input(image, self.size, self.preprocess.get("kernel_size", 3))
        return tensor_image(self.predict_tensor(inputs, style=style))
