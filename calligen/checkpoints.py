"""Only the best inference checkpoint is persisted; no training-state snapshots."""
import math
import os
from pathlib import Path

import torch


class BestCheckpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.best = math.inf

    def update(self, metric, generator, *, model_config, preprocess, step, style):
        if not math.isfinite(metric) or metric >= self.best:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".pt.tmp")
        checkpoint = {
            "format_version": 1,
            "G": {key: value.detach().cpu() for key, value in generator.state_dict().items()},
            "model_config": model_config, "preprocess": preprocess,
            "step": step, "metric": {"name": "val_l1", "value": metric}, "style": style,
        }
        try:
            with temporary.open("wb") as file:
                torch.save(checkpoint, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.best = metric
        return True
