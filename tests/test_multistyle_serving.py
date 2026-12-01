"""CPU tests for one conditional student, style routing and legacy serving."""
import base64
from copy import deepcopy
import importlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest
import torch
from torch import nn

from calligen import multistyle
from calligen.inference import ModelRunner
from experiment.EXP01 import fm


class TinyVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.25))
        self.calls = []

    def forward(self, inputs, time, class_labels=None):
        self.calls.append((inputs.detach().clone(), time.detach().clone(),
                           None if class_labels is None else class_labels.detach().clone()))
        labels = torch.zeros(inputs.shape[0], device=inputs.device) if class_labels is None else class_labels
        value = self.scale * (labels.float().reshape(-1, 1, 1, 1) - 1)
        return SimpleNamespace(sample=value + inputs[:, 1:2] * .1)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint_factory(tmp_path, monkeypatch):
    built = []

    def build(_config):
        model = TinyVelocity()
        built.append(model)
        return model

    monkeypatch.setattr(multistyle, "build_model", build)
    monkeypatch.setattr(fm, "build_model", build)

    def make(legacy=False, changes=None):
        payload = {
            "format_version": 3,
            "model_type": "cfm_pixel_unet" if legacy else multistyle.MODEL_TYPE,
            "model": TinyVelocity().state_dict(),
            "model_config": {"num_class_embeds": 3},
            "preprocess": {"size": 32, "kernel_size": 3},
            "sampling": {"method": "euler", "steps": 4, "seed": 42, "time_scale": 1000.},
            "style": {"id": "wenkai", "name": "霞鹜文楷"},
            "styles": deepcopy(multistyle.STYLES),
            "style_to_index": dict(multistyle.STYLE_TO_INDEX),
            "default_style": "wenkai",
            "step": 10,
        }
        if changes:
            payload.update(changes)
        path = tmp_path / "best.pt"
        torch.save(payload, path)
        return path, built

    return make


def image_data_url():
    image = Image.new("L", (32, 32), 255)
    ImageDraw.Draw(image).line((8, 5, 24, 27), fill=0, width=3)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_velocity_preserves_float_time_input_order_and_style_gradients():
    model = TinyVelocity()
    state, condition = torch.randn(2, 1, 4, 4), torch.ones(2, 1, 4, 4)
    output = multistyle.velocity(model, state, .125, condition, [0, 2])
    inputs, time, labels = model.calls[-1]
    torch.testing.assert_close(inputs[:, :1], state)
    torch.testing.assert_close(inputs[:, 1:], condition)
    torch.testing.assert_close(time, torch.tensor([125., 125.]))
    assert time.dtype == torch.float32 and labels.dtype == torch.long
    output.square().mean().backward()
    assert model.scale.grad.abs() > 0


@pytest.mark.parametrize("labels", [None, -1, 3, .5, True, [0, 1, 2]])
def test_invalid_style_labels_fail_before_forward(labels):
    model = TinyVelocity()
    image = torch.zeros(2, 1, 4, 4)
    with pytest.raises(ValueError):
        multistyle.velocity(model, image, 0., image, labels)
    assert not model.calls


def test_euler_uses_same_noise_across_styles_and_clamps_only_at_end():
    condition = torch.zeros(3, 1, 8, 8)
    model = TinyVelocity()
    result = multistyle.sample(model, condition, style_ids=[0, 1, 2], steps=8,
                              names=["same"] * 3)
    noise = fm.fixed_noise(["same"] * 3, (1, 8, 8), 42, "val")
    expected = (noise + torch.tensor([-.25, 0., .25]).reshape(3, 1, 1, 1)).clamp(-1, 1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(model.calls[0][0][:, :1], noise)
    assert noise.abs().max() > 1
    torch.testing.assert_close(model.calls[-1][1], torch.full((3,), 875.))
    for style in range(3):
        single = multistyle.sample(TinyVelocity(), condition[style:style + 1], style_ids=style,
                                  steps=8, names=["same"])
        torch.testing.assert_close(single[0], result[style])


def test_real_conditional_unet_embedding_receives_gradients():
    config = dict(sample_size=16, in_channels=2, out_channels=1,
                  block_out_channels=[8, 16], norm_num_groups=4, layers_per_block=1,
                  down_block_types=["DownBlock2D", "DownBlock2D"],
                  up_block_types=["UpBlock2D", "UpBlock2D"],
                  resnet_time_scale_shift="scale_shift", num_class_embeds=3)
    model = multistyle.build_model(config)
    inputs = torch.randn(3, 1, 16, 16)
    output = multistyle.velocity(model, inputs, .25, torch.ones_like(inputs), [0, 1, 2])
    output.square().mean().backward()
    gradient = model.class_embedding.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert torch.all(gradient.abs().sum(dim=1) > 0)


def test_runner_switches_styles_without_reloading_or_mutating_default(checkpoint_factory, monkeypatch):
    path, built = checkpoint_factory()
    runner = ModelRunner(path, device="cpu")

    def unexpected_load(*_args, **_kwargs):
        raise AssertionError("Changing style must not load another checkpoint")

    monkeypatch.setattr(torch, "load", unexpected_load)
    inputs = torch.ones(1, 3, 32, 32)
    a = runner.predict_tensor(inputs)
    b = runner.predict_tensor(inputs, "caoshu")
    c = runner.predict_tensor(inputs, "志莽行书")
    again = runner.predict_tensor(inputs, "wenkai")
    torch.testing.assert_close(a, again)
    assert not torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(b, c)
    assert len(built) == 1 and runner.default_style == runner.style["id"] == "wenkai"
    with pytest.raises(ValueError, match="尚未训练"):
        runner.predict_tensor(inputs, "unknown")


@pytest.mark.parametrize("changes", [
    {"style_to_index": {"wenkai": 0, "xingshu": 2, "caoshu": 1}},
    {"style_to_index": {"wenkai": False, "xingshu": 1, "caoshu": 2}},
    {"styles": multistyle.STYLES[:2]},
    {"styles": [multistyle.STYLES[0]] * 3},
    {"default_style": "missing"},
])
def test_invalid_checkpoint_style_metadata_is_rejected(checkpoint_factory, changes):
    path, built = checkpoint_factory(changes=changes)
    with pytest.raises(ValueError):
        ModelRunner(path, device="cpu")
    assert not built


@pytest.mark.parametrize("legacy", [False, True])
def test_http_roundtrip_styles_aliases_default_and_one_model(checkpoint_factory, legacy):
    module = importlib.import_module("web.server.app")
    path, built = checkpoint_factory(legacy=legacy)
    payload = {"image": image_data_url(), "mode": "drawing"}
    with TestClient(module.create_app(path, device="cpu")) as client:
        styles = client.get("/api/styles").json()
        ids = [style["id"] for style in styles["styles"]]
        assert ids == (["wenkai"] if legacy else list(multistyle.STYLE_TO_INDEX))
        health = client.get("/api/health").json()
        assert health["styles"] == ids
        assert health["style"] == health["default_style"] == "wenkai"
        first = client.post("/api/generate-font", json=payload)
        assert first.status_code == 200
        responses = {}
        for style in styles["styles"]:
            response = client.post("/api/generate-font", json={**payload, "style": style["name"]})
            assert response.status_code == 200
            result = response.json()
            assert result["style"] == style["id"]
            png = base64.b64decode(result["generatedImageUrl"].split(",", 1)[1])
            with Image.open(BytesIO(png)) as image:
                assert image.size == (32, 32) and image.format == "PNG"
            responses[style["id"]] = result
        assert first.json() == responses["wenkai"]
        assert client.post("/api/generate-font", json=payload).json() == first.json()
        assert client.post("/api/generate-font", json={**payload, "style": "unknown"}).status_code == 400
        assert len(built) == 1
        assert client.get("/api/health").json()["checkpoint_sha256"] == health["checkpoint_sha256"]
        if not legacy:
            assert len({result["generatedImageUrl"] for result in responses.values()}) == 3


def test_demo_audit_refuses_incomplete_training_before_server_or_gpu(tmp_path, monkeypatch):
    from experiment.EXP04 import audit_demo

    config = {"data_root": str(tmp_path / "weights"), "log_dir": str(tmp_path / "logs"),
              "training": {"arm_steps": 3000}}
    checkpoint = Path(config["data_root"]) / "mopd/checkpoints/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test model hash only")
    log = Path(config["log_dir"]) / "mopd"
    log.mkdir(parents=True)
    summary = {"arm": "mopd", "phase": "train", "reason": "fixed_budget", "steps": 2999,
               "checkpoint": str(checkpoint), "best_step": 2500}
    evaluation = {"arm": "mopd", "checkpoint_sha256": audit_demo.sha256(checkpoint), "step": 2500,
        "styles": {style: {split: {"count": count, "sampling_steps": 32}
                   for split, count in (("val", 425), ("test", 426))} for style in audit_demo.STYLES},
        "cross_probe": {}, "examples": [], "seconds": 1, "retention_pass": False}
    (log / "train_summary.json").write_text(json.dumps(summary))
    (log / "evaluation.json").write_text(json.dumps(evaluation))

    def unexpected_action(*_args, **_kwargs):
        raise AssertionError("Incomplete training must not invoke tools or create a server")

    monkeypatch.setattr(audit_demo.subprocess, "Popen", unexpected_action)
    monkeypatch.setattr(audit_demo.subprocess, "check_output", unexpected_action)
    monkeypatch.setattr(audit_demo, "build_frontend", unexpected_action)
    with pytest.raises(AssertionError, match="training is incomplete"):
        audit_demo.audit(config, "mopd")
    summary["steps"] = 3000
    (log / "train_summary.json").write_text(json.dumps(summary))
    selected, actual_hash, _ = audit_demo.completed_inputs(config, "mopd")
    assert selected == checkpoint and actual_hash == evaluation["checkpoint_sha256"]
    evaluation["styles"]["caoshu"]["test"]["count"] = 425
    (log / "evaluation.json").write_text(json.dumps(evaluation))
    with pytest.raises(AssertionError, match="Incomplete caoshu/test"):
        audit_demo.completed_inputs(config, "mopd")


def test_demo_cleanup_terminates_only_its_owned_process_and_escalates_on_timeout():
    from experiment.EXP04.audit_demo import stop_server

    class OwnedProcess:
        def __init__(self):
            self.returncode = None
            self.calls = []

        def poll(self):
            return self.returncode

        def terminate(self):
            self.calls.append("terminate")

        def wait(self, timeout):
            self.calls.append(("wait", timeout))
            if self.returncode is None:
                raise subprocess.TimeoutExpired("owned demo", timeout)
            return self.returncode

        def kill(self):
            self.calls.append("kill")
            self.returncode = -9

    process = OwnedProcess()
    assert stop_server(process)
    assert process.calls == ["terminate", ("wait", 20), "kill", ("wait", 5)]
    assert stop_server(None)


def test_demo_checks_actual_style_output_dimensions_and_foreground():
    from experiment.EXP04.audit_demo import data_url, read_generated

    image = Image.new("L", (512, 512), 255)
    ImageDraw.Draw(image).line((100, 100, 400, 400), fill=0, width=8)
    payload = {"style": "wenkai", "generatedImageUrl": data_url(image)}
    actual, raw = read_generated(payload, "wenkai")
    assert actual.size == (512, 512) and raw.startswith(b"\x89PNG")
    with pytest.raises(AssertionError, match="wrong canonical style"):
        read_generated(payload, "caoshu")
    with pytest.raises(AssertionError, match="substantial foreground"):
        read_generated({**payload, "generatedImageUrl": data_url(Image.new("L", (512, 512), 255))}, "wenkai")
