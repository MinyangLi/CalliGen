"""Protect the only saved model and verify matching inference preprocessing."""
import hashlib
import json
import math

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from torch import nn

from calligen.checkpoints import BestCheckpoint
from calligen.data import DistributedEvalSampler, PairedFontDataset
from calligen.imaging import image_tensor, prepare_input, skeleton_bitmap, white_grayscale
from calligen.inference import ModelRunner
from calligen.models import ResnetGenerator
from calligen.training import parse_args, train
from web.server.app import decode_image


def save(saver, model, metric, step=1):
    return saver.update(metric, model, model_config={"test": True},
                        preprocess={"size": 32, "kernel_size": 3}, step=step,
                        style={"id": "test", "name": "test"})


def test_only_strict_improvements_replace_the_single_inference_checkpoint(tmp_path):
    model = nn.Linear(2, 3)
    saver = BestCheckpoint(tmp_path / "best.pt")
    assert save(saver, model, .2)
    original = saver.path.read_bytes()
    for metric in (.3, .2, math.nan, math.inf, -math.inf):
        assert not save(saver, model, metric)
        assert saver.path.read_bytes() == original
    with torch.no_grad():
        model.weight.fill_(7)
    assert save(saver, model, .1, step=9)
    checkpoint = torch.load(saver.path, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 9 and checkpoint["metric"]["value"] == .1
    assert torch.equal(checkpoint["G"]["weight"], model.weight)
    assert not {"D", "opt_G", "opt_D", "optimizer"} & checkpoint.keys()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["best.pt"]


def test_new_training_preserves_existing_checkpoint_before_accessing_gpu(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoints/best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"existing trained model")
    args = parse_args(["--data_dir", str(tmp_path / "data"), "--out_dir", str(tmp_path)])

    def unexpected_gpu_access():
        raise AssertionError("GPU accessed before checking the existing model")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_gpu_access)
    with pytest.raises(FileExistsError, match="Preserving"):
        train(args)
    assert checkpoint.read_bytes() == b"existing trained model"


@pytest.mark.parametrize("failure_point", ["serialize", "replace"])
def test_interrupted_save_preserves_the_previous_model(tmp_path, monkeypatch, failure_point):
    import calligen.checkpoints as module
    model = nn.Linear(2, 3)
    saver = BestCheckpoint(tmp_path / "best.pt")
    save(saver, model, .2)
    original = hashlib.sha256(saver.path.read_bytes()).hexdigest()

    def fail(*_args, **_kwargs):
        raise OSError("simulated write failure")

    if failure_point == "serialize":
        monkeypatch.setattr(module.torch, "save", fail)
    else:
        monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        save(saver, model, .1)
    assert saver.best == .2
    assert hashlib.sha256(saver.path.read_bytes()).hexdigest() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["best.pt"]


def test_validation_shards_cover_an_odd_sized_dataset_exactly_once():
    shards = [list(DistributedEvalSampler(range(425), rank, 2)) for rank in range(2)]
    assert not set(shards[0]) & set(shards[1])
    assert sorted(shards[0] + shards[1]) == list(range(425))


def test_transparent_pixels_are_white_and_strokes_survive_preprocessing():
    image = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    ImageDraw.Draw(image).line((25, 30, 75, 170), fill=(0, 0, 0, 255), width=8)
    gray = np.asarray(white_grayscale(image, 128))
    tensor = prepare_input(image, 128)
    assert gray[0, 0] == 255
    assert np.count_nonzero(gray < 128) > 50
    assert tensor.shape == (1, 3, 128, 128)
    assert tensor.min() == -1 and tensor.max() == 1
    assert torch.equal(tensor[:, 0], tensor[:, 1])


def test_prepared_training_pair_matches_http_and_cli_preprocessing(tmp_path):
    target = Image.new("L", (512, 512), 255)
    ImageDraw.Draw(target).line((100, 100, 400, 400), fill=0, width=20)
    target.save(tmp_path / "target.png")
    skeleton_bitmap(target).save(tmp_path / "source.png")
    manifest = {"size": 512, "kernel_size": 3, "samples": [
        {"split": "test", "source": "source.png", "target": "target.png"}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    pair = PairedFontDataset(data_dir=tmp_path, split="test")[0]
    assert torch.equal(pair["A"], prepare_input(target)[0])
    assert torch.equal(pair["B"], image_tensor(target))


@pytest.mark.parametrize("metadata", [True, False])
def test_model_loader_reads_metadata_and_legacy_generator_checkpoints(tmp_path, metadata):
    config = {"in_channels": 3, "out_channels": 3, "ngf": 8, "n_blocks": 9}
    model = ResnetGenerator(**config)
    checkpoint = {"G": model.state_dict()}
    if metadata:
        checkpoint.update(model_config=config, preprocess={"size": 32, "kernel_size": 3})
    path = tmp_path / "best.pt"
    torch.save(checkpoint, path)
    runner = ModelRunner(path, device="cpu", size=32, ngf=None if metadata else 8)
    assert runner.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    result = runner.predict_tensor(torch.ones(1, 3, 32, 32))
    assert result.shape == (1, 3, 32, 32) and torch.isfinite(result).all()


@pytest.mark.parametrize("payload", ["bad", "data:image/png;base64,bad!", "data:image/png;base64,"])
def test_decode_rejects_invalid_images(payload):
    with pytest.raises(ValueError):
        decode_image(payload)
