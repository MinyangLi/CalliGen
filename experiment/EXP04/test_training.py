"""CPU checks for the scientific invariants of EXP04; no GPU jobs or weights."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from experiment.EXP04.training import (BalancedBatches, STYLES, generator,
    initialize_student, kd_weight, learning_rate, probability_path, rollout_states,
    new_ema, selection_key, source_style_ids, stratified_indices, update_ema, velocity_mse)


class TrainingTests(unittest.TestCase):
    def test_global_source_distribution_is_exact_after_sharding(self):
        for desired in range(3):
            ids = source_style_ids(desired, rng=generator(42, desired))
            self.assertEqual(Counter(ids), {q: 4 if q == desired else 2 for q in range(3)})
            for world in (2, 4):
                self.assertEqual(Counter(q for rank in range(world) for q in ids[rank::world]), Counter(ids))

    def test_batch_sampler_preserves_anchors_across_arms_and_oom_microbatch(self):
        for world in (2, 4):
            arguments = dict(lengths=[17, 18, 19], seed=42, steps=2, world=world)
            for rank in range(world):
                anchors = list(BalancedBatches(**arguments, rank=rank, distill=False))
                kd_batches = list(BalancedBatches(**arguments, rank=rank, distill=True))
                self.assertEqual(anchors, kd_batches[::2])
                small = list(BalancedBatches(**arguments, rank=rank, microbatch=1, distill=True))
                self.assertEqual([item for batch in kd_batches[::2] for item in batch],
                                 [item for batch in small[::2] for item in batch])
                self.assertEqual([item for batch in kd_batches[1::2] for item in batch],
                                 [item for batch in small[1::2] for item in batch])
            ranks = [list(BalancedBatches(**arguments, rank=r, distill=True)) for r in range(world)]
            accumulation = 8 // (world * 2)
            for desired in range(3):
                start = desired * 2 * accumulation
                positions = range(start, start + 2 * accumulation)
                source = [q for batches in ranks for position in positions if position % 2
                          for q, _ in batches[position]]
                self.assertEqual(Counter(source), {q: 4 if q == desired else 2 for q in range(3)})
                anchors = [item for batches in ranks for position in positions if position % 2 == 0
                           for item in batches[position]]
                self.assertEqual(len(anchors), 8)
                self.assertEqual(len(set(anchors)), 8)

    def test_stratification_covers_four_distinct_noise_regimes(self):
        for seed in range(20):
            indices = stratified_indices(rng=generator(seed))
            self.assertEqual([i // 8 for i in indices], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            stratified_indices(31, 4)

    def test_fm_time_direction_and_velocity(self):
        target, noise = torch.tensor([2., 3., 4.]), torch.tensor([-2., -3., -4.])
        state, velocity = probability_path(target, noise, torch.tensor([0., .5, 1.]))
        torch.testing.assert_close(state, torch.tensor([-2., 0., 4.]))
        torch.testing.assert_close(velocity, target - noise)

    def test_accumulation_matches_full_global_multistyle_loss_and_gradient(self):
        g = generator(42)
        inputs = torch.randn(3, 8, 4, 2, generator=g)
        targets = torch.randn(3, 8, 4, 2, generator=g)
        full = torch.tensor(.7, requires_grad=True)
        ((inputs * full - targets).square().mean()).backward()
        gradient = torch.zeros_like(full)
        losses = []
        # DDP averages two rank gradients, each rank accumulates three styles,
        # two microbatches per style and four selected timesteps.
        for rank in range(2):
            value = torch.tensor(.7, requires_grad=True)
            local_loss = 0.
            for style in range(3):
                x, y = inputs[style, rank::2], targets[style, rank::2]
                for micro in range(2):
                    for k in range(4):
                        loss = velocity_mse(x[micro * 2:micro * 2 + 2, k] * value,
                                            y[micro * 2:micro * 2 + 2, k]) / (3 * 2 * 4)
                        local_loss += loss.detach()
                        loss.backward()
            gradient += value.grad / 2
            losses.append(local_loss)
        torch.testing.assert_close(gradient, full.grad)
        torch.testing.assert_close(sum(losses) / 2, (inputs * full - targets).square().mean())

    def test_only_requested_style_and_student_receive_gradients(self):
        embedding = nn.Embedding(3, 2)
        nn.init.zeros_(embedding.weight)
        teacher = torch.ones(2, 2, requires_grad=True)
        loss = velocity_mse(embedding(torch.tensor([1, 1])), teacher)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(float(embedding.weight.grad[0].abs().sum()), 0.)
        self.assertGreater(float(embedding.weight.grad[1].abs().sum()), 0.)
        self.assertEqual(float(embedding.weight.grad[2].abs().sum()), 0.)

    def test_euler_rollout_is_current_detached_unclipped_and_complete(self):
        model = nn.Linear(1, 1)
        model.train()
        calls = []

        def velocity(model, state, times, condition, style_id, time_scale):
            calls.append((float(times[0]), torch.is_grad_enabled(), model.training, style_id))
            return torch.ones_like(state) * 64

        x = torch.zeros(2, 1, 2, 2, requires_grad=True)
        states = rollout_states(model, x.detach(), 2, x, [0, 9, 16, 31], velocity)
        self.assertEqual(len(calls), 32)
        self.assertTrue(all(not grad and not training and style == 2 for _, grad, training, style in calls))
        self.assertTrue(model.training)
        for k, state in zip((0, 9, 16, 31), states):
            self.assertFalse(state.requires_grad)
            self.assertFalse(torch.is_inference(state))
            torch.testing.assert_close(state, torch.full_like(state, k * 2.))
        self.assertIsNone(x.grad)

    def test_euler_transition_and_normalized_velocity_objectives_agree(self):
        g = generator(7)
        x, s, t = [torch.randn(2, 1, 4, 4, generator=g) for _ in range(3)]
        dt = 1 / 32
        transition = ((x + dt * s) - (x + dt * t)).square().mean() / dt**2
        torch.testing.assert_close(transition, velocity_mse(s, t))

    def test_rollout_rejects_failure_after_last_supervised_state(self):
        model = nn.Linear(1, 1)

        def velocity(model, state, times, condition, style_id, time_scale):
            return torch.full_like(state, float("inf") if float(times[0]) > .95 else 1.)

        x = torch.zeros(1, 1, 1, 1)
        with self.assertRaises(FloatingPointError):
            rollout_states(model, x, 0, x, [0, 8, 16, 24], velocity)
        self.assertTrue(model.training)

    def test_initialization_only_adds_zero_style_embedding(self):
        class Toy(nn.Module):
            def __init__(self, conditional):
                super().__init__()
                self.backbone = nn.Linear(2, 2)
                if conditional:
                    self.class_embedding = nn.Embedding(3, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.pt"
            teacher = Toy(False)
            torch.save({"model": teacher.state_dict()}, path)
            student = initialize_student({}, path, lambda _: Toy(True))
            torch.testing.assert_close(student.backbone.weight, teacher.backbone.weight)
            self.assertEqual(float(student.class_embedding.weight.detach().abs().sum()), 0.)
            bad = dict(teacher.state_dict())
            bad["unexpected"] = torch.tensor(1.)
            torch.save({"model": bad}, path)
            with self.assertRaises(ValueError):
                initialize_student({}, path, lambda _: Toy(True))

    def test_all_three_arms_start_from_identical_best_ema_with_fresh_ema(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(2, 2)
                self.class_embedding = nn.Embedding(3, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warmup.pt"
            best_ema = Toy()
            torch.save({"model": best_ema.state_dict(), "style_to_index": dict(zip(STYLES, range(3)))}, path)
            students = [initialize_student({}, path, lambda _: Toy(), warm_start=True) for _ in range(3)]
            emas = [new_ema(student) for student in students]
            for student, ema in zip(students, emas):
                for key, value in best_ema.state_dict().items():
                    torch.testing.assert_close(student.state_dict()[key], value)
                    torch.testing.assert_close(ema.state_dict()[key], value)
                self.assertFalse(ema.training)
                self.assertTrue(all(not p.requires_grad for p in ema.parameters()))
            with torch.no_grad():
                students[0].class_embedding.weight.add_(1)
            torch.testing.assert_close(students[1].class_embedding.weight, best_ema.class_embedding.weight)
            torch.testing.assert_close(emas[0].class_embedding.weight, best_ema.class_embedding.weight)

    def test_selection_prioritizes_worst_style_before_average(self):
        teacher = dict(zip(STYLES, (.01, .02, .03)))
        balanced = {s: teacher[s] * 1.02 for s in STYLES}
        lopsided = {s: teacher[s] * ratio for s, ratio in zip(STYLES, (.5, .5, 1.03))}
        self.assertLess(selection_key(balanced, teacher), selection_key(lopsided, teacher))
        with self.assertRaises(ValueError):
            selection_key(balanced, {**teacher, "wenkai": 0.})

    def test_learning_rate_kd_ramp_and_ema(self):
        settings = {"lr_warmup_steps": 200, "learning_rate": 2e-5,
                    "minimum_learning_rate": 2e-6, "kd_ramp_steps": 300, "kd_weight": 1.}
        self.assertAlmostEqual(learning_rate(200, 3000, settings), 2e-5)
        self.assertAlmostEqual(learning_rate(3000, 3000, settings), 2e-6)
        self.assertEqual(kd_weight(1, settings), 0.)
        self.assertEqual(kd_weight(300, settings), 1.)
        self.assertEqual(kd_weight(1, settings, preflight=True), 1.)
        source, ema = nn.Linear(2, 1), nn.Linear(2, 1)
        with torch.no_grad():
            for p in source.parameters():
                p.fill_(2.)
            for p in ema.parameters():
                p.zero_()
        update_ema(ema, source, .75)
        self.assertTrue(all(torch.equal(p, torch.full_like(p, .5)) for p in ema.parameters()))


if __name__ == "__main__":
    unittest.main()
