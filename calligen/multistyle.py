"""Shared conditional Flow Matching model and inference for EXP04."""
import torch

from experiment.EXP01.fm import autocast, fixed_noise

MODEL_TYPE = "cfm_pixel_unet_multistyle"
STYLE_TO_INDEX = {"wenkai": 0, "xingshu": 1, "caoshu": 2}
STYLES = [
    {"id": "wenkai", "name": "霞鹜文楷", "description": "文楷笔画风格"},
    {"id": "xingshu", "name": "志莽行书", "description": "行书笔画风格"},
    {"id": "caoshu", "name": "流江毛笔草书", "description": "草书笔画风格"},
]


def build_model(config):
    from diffusers import UNet2DModel

    config = dict(config)
    config.setdefault("num_class_embeds", len(STYLE_TO_INDEX))
    if config["num_class_embeds"] != len(STYLE_TO_INDEX):
        raise ValueError("EXP04 requires exactly three style embeddings")
    if config.get("class_embed_type") is not None:
        raise ValueError("EXP04 requires learned categorical style embeddings")
    return UNet2DModel(**config)


def _style_labels(style_ids, batch_size, device):
    if style_ids is None:
        raise ValueError("Style labels are required for the multistyle model")
    labels = torch.as_tensor(style_ids, device=device)
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("Style labels must be integer indices")
    if labels.ndim == 0:
        labels = labels.expand(batch_size)
    if labels.shape != (batch_size,):
        raise ValueError("Provide one style label per image")
    if torch.any((labels < 0) | (labels >= len(STYLE_TO_INDEX))):
        raise ValueError("Style labels must be in [0, 2]")
    return labels.long()


def velocity(model, state, time, condition, style_ids, time_scale=1000.):
    """Predict velocity with gradients; time runs from noise (0) to image (1)."""
    labels = _style_labels(style_ids, state.shape[0], state.device)
    time = torch.as_tensor(time, device=state.device, dtype=torch.float32)
    if time.ndim == 0:
        time = time.expand(state.shape[0])
    if time.shape != (state.shape[0],):
        raise ValueError("Provide one time per image")
    return model(torch.cat((state, condition), dim=1), time * time_scale,
                 class_labels=labels).sample


@torch.inference_mode()
def sample(model, condition, *, style_ids, steps=32, seed=42, names=None,
           namespace="val", time_scale=1000.):
    """Euler inference, with identical noise for equal names regardless of style.

    Training rollout must use its own no_grad loop: inference tensors returned
    here are not suitable as saved states for a later autograd pass.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("Sampling steps must be a positive integer")
    labels = _style_labels(style_ids, condition.shape[0], condition.device)
    names = names if names is not None else ["interactive"] * condition.shape[0]
    if len(names) != condition.shape[0]:
        raise ValueError("Provide one noise name per image")
    state = fixed_noise(names, condition.shape[1:], seed, namespace).to(condition.device)
    for index in range(steps):
        with autocast(condition.device):
            predicted = velocity(model, state, index / steps, condition, labels, time_scale)
        state = state + predicted.float() / steps
        if not torch.isfinite(state).all():
            raise FloatingPointError("Non-finite ODE state")
    return state.clamp(-1, 1)
