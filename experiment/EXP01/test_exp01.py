"""CPU checks for CFM semantics, preservation of best weights and model dispatch."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fm
from prepare import CenterlineUNet, compose, make_records, resize_foreground

torch.set_num_threads(2)


def tiny_config():
    config = fm.load_config()
    config["model"].update(sample_size=32, block_out_channels=[16, 32, 64], norm_num_groups=8,
                           attention_head_dim=8,
                           down_block_types=["DownBlock2D", "DownBlock2D", "AttnDownBlock2D"],
                           up_block_types=["AttnUpBlock2D", "UpBlock2D", "UpBlock2D"])
    return config


class MathTests(unittest.TestCase):
    def test_path_endpoints_and_target(self):
        noise, target = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        a, v = fm.probability_path(target, noise, torch.zeros(2))
        b, _ = fm.probability_path(target, noise, torch.ones(2))
        torch.testing.assert_close(a, noise)
        torch.testing.assert_close(b, target)
        torch.testing.assert_close(v, target - noise)

    def test_float_time_embedding_and_input_order(self):
        class Capture(nn.Module):
            def forward(self, pixels, time):
                self.pixels, self.time = pixels, time
                return type("Output", (), {"sample": pixels[:, :1]})()
        model = Capture()
        state, condition = torch.randn(2, 1, 4, 4), torch.ones(2, 1, 4, 4)
        fm.velocity(model, state, .125, condition)
        self.assertEqual(model.time.dtype, torch.float32)
        torch.testing.assert_close(model.time, torch.tensor([125., 125.]))
        torch.testing.assert_close(model.pixels[:, :1], state)
        torch.testing.assert_close(model.pixels[:, 1:], condition)

    def test_euler_constant_velocity_and_batch_independent_noise(self):
        class Constant(nn.Module):
            def forward(self, inputs, time):
                return type("Output", (), {"sample": torch.ones_like(inputs[:, :1]) * .25})()
        condition = torch.zeros(2, 1, 8, 8)
        output = fm.sample(Constant(), condition, steps=8, names=["a", "b"], seed=42)
        expected = (fm.fixed_noise(["a", "b"], (1, 8, 8), 42, "val") + .25).clamp(-1, 1)
        torch.testing.assert_close(output, expected)
        for index, name in enumerate(("a", "b")):
            single = fm.sample(Constant(), condition[index:index + 1], steps=8, names=[name], seed=42)
            torch.testing.assert_close(single[0], output[index])

    def test_ema_is_average_not_reference(self):
        model, ema = nn.Linear(2, 1, bias=False), nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
            ema.weight.zero_()
        fm.update_ema(ema, model, .75)
        torch.testing.assert_close(ema.weight, torch.full_like(ema.weight, .5))
        self.assertNotEqual(ema.weight.data_ptr(), model.weight.data_ptr())

    def test_learning_rate_schedule(self):
        settings = fm.load_config()["training"]
        self.assertAlmostEqual(fm.learning_rate(0, settings), 1e-4 / 2000)
        self.assertAlmostEqual(fm.learning_rate(1999, settings), 1e-4)
        self.assertAlmostEqual(fm.learning_rate(99999, settings), 1e-5)

    def test_full_validation_shards_have_no_padding(self):
        shards = [list(fm.EvalShard(range(425), rank, 2)) for rank in (0, 1)]
        self.assertEqual([len(x) for x in shards], [213, 212])
        self.assertEqual(sorted(shards[0] + shards[1]), list(range(425)))


class ArtifactTests(unittest.TestCase):
    def test_best_only_strict_finite_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            saver = fm.BestOnly(path)
            model, config = nn.Linear(2, 1), tiny_config()
            metadata = dict(config=config, step=1, manifest_hash="test")
            self.assertFalse(saver.update(float("nan"), model, **metadata))
            self.assertFalse(path.exists())
            self.assertTrue(saver.update(.2, model, **metadata))
            old_hash = fm.sha256(path)
            self.assertFalse(saver.update(.2, model, **metadata))
            self.assertFalse(saver.update(.3, model, **metadata))
            with patch("fm.os.replace", side_effect=OSError("simulated disk error")):
                with self.assertRaises(OSError):
                    saver.update(.1, model, **metadata)
            self.assertEqual(fm.sha256(path), old_hash)
            self.assertEqual(saver.best, .2)
            self.assertEqual([p.name for p in path.parent.iterdir()], ["best.pt"])
            payload = torch.load(path, weights_only=True)
            self.assertEqual(payload["model_type"], "cfm_pixel_unet")
            for forbidden in ("optimizer", "D", "G", "raw_model", "ema_model"):
                self.assertNotIn(forbidden, payload)

    def test_neural_extractor_architecture_and_layouts(self):
        extractor = CenterlineUNet().eval()
        with torch.inference_mode():
            self.assertEqual(extractor(torch.zeros(1, 1, 256, 256)).shape, (1, 1, 256, 256))
        real = Image.new("L", (100, 100), 255)
        ImageDraw.Draw(real).line((10, 10, 90, 90), fill=0, width=15)
        mask = np.zeros((100, 100), dtype=bool)
        np.fill_diagonal(mask, True)
        self.assertTrue(resize_foreground(mask, (10, 10)).any())
        glyphs = {"永": (real, mask)}
        for layout in ("H", "V", "SL", "SR"):
            target, source = compose("永" * 5, layout, glyphs)
            self.assertEqual(target.size, (512, 512))
            self.assertTrue((np.asarray(source) == 0).any())
            self.assertTrue((np.asarray(source)[:32] == 255).all())

    def test_same_character_split_and_composition_counts(self):
        config = fm.load_config()
        splits, records = make_records(config["font"], config["seed"])
        self.assertEqual({s: sum(r["split"] == s for r in records) for s in splits},
                         {"train": 7651, "val": 425, "test": 426})
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(set(splits[a]) & set(splits[b]))
        for row in records:
            self.assertTrue(set(row["text"]) <= set(splits[row["split"]]))

    def test_time_conditioned_unet_backward_and_linear_output(self):
        model = fm.build_model(tiny_config()["model"])
        state, condition = torch.randn(1, 1, 32, 32), torch.ones(1, 1, 32, 32)
        output = fm.velocity(model, state, .2, condition)
        self.assertEqual(output.shape, state.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(model.conv_in.weight.grad).all())
        self.assertGreater(model.time_embedding.linear_1.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.conv_out.weight.zero_()
            model.conv_out.bias.fill_(3)
            self.assertGreater(fm.velocity(model, state, .2, condition).min().item(), 1)

    def test_fm_checkpoint_works_through_project_runner(self):
        from calligen.inference import ModelRunner
        config = tiny_config()
        config["sampling"]["steps"] = 2
        model = fm.build_model(config["model"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            fm.BestOnly(path).update(.1, model, config=config, step=4, manifest_hash="test")
            runner = ModelRunner(path, device="cpu")
            self.assertEqual(runner.model_type, fm.MODEL_TYPE)
            self.assertEqual(runner.sha256, fm.sha256(path))
            source = torch.zeros(1, 3, 32, 32)
            a, b = runner.predict_tensor(source), runner.predict_tensor(source)
            self.assertEqual(a.shape, source.shape)
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
