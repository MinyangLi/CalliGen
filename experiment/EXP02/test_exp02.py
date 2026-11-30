"""Meaningful CPU checks for gradient routing, geometry, paired controls and protection."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

torch.set_num_threads(4)


class LossTests(unittest.TestCase):
    def setUp(self):
        self.config = c.load_config()
        self.reference = torch.zeros(1, 1, 32, 32)
        self.reference[:, :, 6:26, 15] = 1

    def test_geometry_tolerance_missing_extra_and_empty_strokes(self):
        r = self.reference
        self.assertAlmostEqual(float(c.tolerant_soft_f1(r, r)), 1.)
        self.assertAlmostEqual(float(c.tolerant_soft_f1(r.roll(1, -1), r)), 1.)
        thick = F.max_pool2d(r, 3, 1, 1)
        self.assertAlmostEqual(float(c.tolerant_soft_f1(thick, r)), 1.)
        self.assertEqual(float(c.tolerant_soft_f1(r.roll(6, -1), r)), 0.)
        missing = r.clone(); missing[:, :, 16:, :] = 0
        extra = r.clone(); extra[:, :, 6:26, 25] = 1
        for bad in (missing, extra, torch.zeros_like(r), torch.ones_like(r)):
            self.assertLess(float(c.tolerant_soft_f1(bad, r)), .95)

    def test_no_eligible_time_preserves_zero_gradient_path(self):
        teacher = nn.Conv2d(1, 1, 1).requires_grad_(False)
        prediction = torch.randn(2, 1, 32, 32, requires_grad=True)
        with patch.object(teacher, "forward", side_effect=AssertionError("teacher must not run")):
            loss, count = c.roundtrip_loss(teacher, torch.zeros_like(prediction), prediction,
                torch.tensor([.1, .49]), torch.ones_like(prediction), self.config)
        loss.backward()
        self.assertEqual(count, 0)
        self.assertEqual(float(prediction.grad.abs().sum()), 0.)

    def test_masked_mean_is_over_original_batch(self):
        teacher = nn.Conv2d(1, 1, 1).eval().requires_grad_(False)
        state = torch.zeros(2, 1, 32, 32)
        condition = 1 - 2 * self.reference.repeat(2, 1, 1, 1)
        prediction = torch.zeros_like(state, requires_grad=True)
        full, count = c.roundtrip_loss(teacher, state, prediction, torch.tensor([.75, .25]), condition, self.config)
        single, _ = c.roundtrip_loss(teacher, state[:1], prediction[:1], torch.tensor([.75]), condition[:1], self.config)
        torch.testing.assert_close(full * 2, single)
        self.assertEqual(count, 1)
        full.backward()
        self.assertGreater(float(prediction.grad[0].abs().sum()), 0.)
        self.assertEqual(float(prediction.grad[1].abs().sum()), 0.)

    def test_actual_hf_extractor_routes_gradient_to_generator_only(self):
        config = self.config
        teacher = c.load_extractor(config, torch.device("cpu"))
        before = {k: t.clone() for k, t in teacher.state_dict().items()}
        dataset = c.FontPairs(config["dataset_root"], "val")
        row = dataset[0]
        target, condition = row["target"][None], row["condition"][None]
        generator = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.SiLU(), nn.Conv2d(4, 1, 3, padding=1))
        times = torch.tensor([.75])
        state, _ = c.probability_path(target, torch.randn_like(target), times)
        prediction = generator(torch.cat((state, condition), 1))
        loss, count = c.roundtrip_loss(teacher, state, prediction, times, condition, config)
        loss.backward()
        self.assertEqual(count, 1)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in generator.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in generator.parameters()), 0.)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(torch.equal(t, before[k]) for k, t in teacher.state_dict().items()))

    def test_zero_weight_reproduces_control_updates(self):
        torch.manual_seed(42)
        a = nn.Conv2d(2, 1, 3, padding=1)
        b = deepcopy(a)
        teacher = nn.Conv2d(1, 1, 1).requires_grad_(False)
        opts = [torch.optim.AdamW(net.parameters(), lr=2e-5) for net in (a, b)]
        condition = 1 - 2 * self.reference.repeat(2, 1, 1, 1)
        for _ in range(3):
            target, noise, times = torch.randn_like(condition), torch.randn_like(condition), torch.tensor([.8, .2])
            state, expected = c.probability_path(target, noise, times)
            for arm, net, opt in zip(c.ARMS, (a, b), opts):
                opt.zero_grad(set_to_none=True)
                pred = net(torch.cat((state, condition), 1))
                loss = (pred - expected).square().mean()
                if arm == "consistency":
                    cons, _ = c.roundtrip_loss(teacher, state, pred, times, condition, self.config)
                    loss = loss + 0 * cons
                loss.backward(); opt.step()
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())))

    def test_independent_geometry_metric(self):
        r = 1 - 2 * self.reference
        self.assertAlmostEqual(c.hard_geometry_f1(r, r)[0], 1.)
        self.assertAlmostEqual(c.hard_geometry_f1(r.roll(2, -1), r)[0], 1.)
        self.assertEqual(c.hard_geometry_f1(torch.ones_like(r), r)[0], 0.)
        self.assertLess(c.hard_geometry_f1(r.roll(6, -1), r)[0], .1)


class ExperimentTests(unittest.TestCase):
    def test_output_paths_cannot_overlap_exp01(self):
        config = c.load_config()
        protected = Path(config["initial_checkpoint"]).parents[1]
        for root in (protected, protected / "EXP02", protected.parent):
            bad = {**config, "data_root": str(root)}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError): c.load_config(path)
        for arm in c.ARMS:
            self.assertFalse(c.checkpoint_path(config, arm).is_relative_to(protected))

    def test_warmup_and_weight_ramp(self):
        config = c.load_config()
        self.assertEqual(c.consistency_weight(0, config), 0.)
        self.assertAlmostEqual(c.consistency_weight(500, config), .005)
        self.assertAlmostEqual(c.consistency_weight(5000, config), .01)
        self.assertAlmostEqual(c.learning_rate(199, config["training"]), 2e-5)
        self.assertAlmostEqual(c.learning_rate(4999, config["training"]), 2e-6)

    def test_plateau_uses_cumulative_improvement_and_joint_gate(self):
        settings = c.load_config()["early_stopping"]
        a = c.Plateau({"l1": .1, "geometry_f1": .9}, settings)
        b = c.Plateau({"l1": .1, "geometry_f1": .9}, settings)
        self.assertFalse(a.update({"l1": .0998, "geometry_f1": .9001}))
        self.assertFalse(a.update({"l1": .0996, "geometry_f1": .9002}))
        self.assertFalse(a.update({"l1": .0994, "geometry_f1": .9003}))
        self.assertEqual(a.stale, 0)
        for _ in range(3): stopped_b = b.update({"l1": .1, "geometry_f1": .9})
        self.assertTrue(stopped_b)
        self.assertFalse(a.stale >= settings["patience"] and stopped_b)
        self.assertFalse(a.update({"l1": .0995, "geometry_f1": .902}))

    def test_best_only_keeps_baseline_and_handles_atomic_failure(self):
        config = c.load_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            saver = c.BestOnly(path)
            net = nn.Conv2d(2, 1, 1)
            kw = {"config": config, "manifest_hash": "test"}
            self.assertTrue(saver.update(.01, net, step=0, **kw))
            digest = c.sha256(path)
            self.assertFalse(saver.update(.02, net, step=1000, **kw))
            self.assertEqual(c.sha256(path), digest)
            with patch("experiment.EXP01.fm.os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError): saver.update(.005, net, step=2000, **kw)
            self.assertEqual(c.sha256(path), digest)
            self.assertEqual([p.name for p in path.parent.iterdir()], ["best.pt"])
            self.assertTrue(saver.update(.005, net, step=2000, **kw))
            self.assertEqual(torch.load(path, weights_only=True)["step"], 2000)


if __name__ == "__main__":
    unittest.main()
