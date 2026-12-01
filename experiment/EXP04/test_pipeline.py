"""CPU integration checks for launch safety, artifact compatibility and real DDP."""
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from experiment.EXP04 import common
from experiment.EXP04.training import probability_path, rollout_states, velocity_mse


def script_module(name):
    spec = importlib.util.spec_from_file_location(f"exp04_{name}_test_target", common.HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Standalone launch/stop intentionally import their sibling common module.
    with patch.dict("sys.modules", {"common": common}):
        spec.loader.exec_module(module)
    return module


class TinyConditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(.1))
        self.bias = nn.Parameter(torch.tensor(.2))
        self.style = nn.Embedding(3, 1)
        nn.init.zeros_(self.style.weight)

    def forward(self, state, times, condition, label):
        labels = torch.full((len(state),), label, dtype=torch.long)
        return (self.gain * state + self.bias * condition
                + self.style(labels).reshape(-1, 1, 1, 1)
                + .01 * times.reshape(-1, 1, 1, 1))


def tiny_velocity(model, state, times, condition, style_id, time_scale=1000.):
    return model(state, times, condition, style_id)


def ddp_worker(rank, init_path, output_dir, world):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank,
                            world_size=world, timeout=timedelta(seconds=30))
    try:
        rng = torch.Generator().manual_seed(42)
        condition, target, noise = [torch.randn(3, 8, 1, 2, 2, generator=rng) for _ in range(3)]
        times = torch.linspace(.1, .9, 8)
        results = {}
        # The zero-weight case matters: the last synchronized backward is KD,
        # but it must still reduce all preceding unsynchronized FM gradients.
        for microbatch, kd_weight in ((2, 0.), (2, 1.), (1, 0.), (1, 1.)):
            raw = TinyConditional()
            model = DDP(raw, broadcast_buffers=False)
            model.train()
            reference = deepcopy(raw)
            accumulation = 8 // (world * microbatch)
            for style in range(3):
                for micro in range(accumulation):
                    indices = list(range(rank, 8, world))[micro * microbatch:(micro + 1) * microbatch]
                    c, y, z = condition[style, indices], target[style, indices], noise[style, indices]
                    t = times[indices]
                    state, expected = probability_path(y, z, t)
                    with model.no_sync():
                        loss = velocity_mse(tiny_velocity(model, state, t, c, style), expected)
                        (loss / (3 * accumulation)).backward()
                    selected = [0, 8, 16, 24]
                    states = rollout_states(raw, c, style, z, selected, tiny_velocity)
                    for j, (k, state) in enumerate(zip(selected, states)):
                        t = torch.full((len(state),), k / 32)
                        teacher = -.2 * state + .5 * c + style * .1
                        sync = style == 2 and micro == accumulation - 1 and j == 3
                        with nullcontext() if sync else model.no_sync():
                            loss = velocity_mse(tiny_velocity(model, state, t, c, style), teacher)
                            (loss * kd_weight / (3 * accumulation * 4)).backward()
            full_loss = 0.
            for style in range(3):
                c, y, z = condition[style], target[style], noise[style]
                state, expected = probability_path(y, z, times)
                full_loss = full_loss + velocity_mse(tiny_velocity(reference, state, times, c, style), expected) / 3
                selected = [0, 8, 16, 24]
                states = rollout_states(reference, c, style, z, selected, tiny_velocity)
                for k, state in zip(selected, states):
                    t = torch.full((len(state),), k / 32)
                    teacher = -.2 * state + .5 * c + style * .1
                    full_loss = full_loss + velocity_mse(tiny_velocity(reference, state, t, c, style), teacher) * kd_weight / 12
            full_loss.backward()
            for (name, actual), (_, expected) in zip(raw.named_parameters(), reference.named_parameters()):
                torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-6)
            results[f"{microbatch}:{kd_weight}"] = {name: p.grad for name, p in raw.named_parameters()}
        torch.save(results, Path(output_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


class PipelineTests(unittest.TestCase):
    def test_config_rejects_output_source_overlap_gpu_and_batch_changes(self):
        valid = common.load_config()
        changes = [
            lambda c: c.update(data_root=c["styles"]["wenkai"]["dataset_root"]),
            lambda c: c["styles"]["wenkai"].update(checkpoint=str(common.OUTPUT_ROOT / "teacher.pt")),
            lambda c: c.update(gpus=[2, 3]),
            lambda c: c["training"].update(global_batch=48),
            lambda c: c["training"].update(batch_per_gpu=1, gradient_accumulation=1),
            lambda c: c["model"].update(num_class_embeds=4),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for change in changes:
                c = deepcopy(valid)
                change(c)
                path.write_text(json.dumps(c))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    common.load_config(path)
            fallback = deepcopy(valid)
            fallback["training"].update(batch_per_gpu=1, gradient_accumulation=2)
            path.write_text(json.dumps(fallback))
            self.assertEqual(common.load_config(path)["training"]["global_batch"], 24)

    def test_failure_specific_oom_retry_ignores_other_arms_phases_and_runs(self):
        launch = script_module("launch")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "failures"
            directory.mkdir()
            path = directory / "failure.json"
            config = {"log_dir": tmp}
            since = time.time() - 10
            original = {"run_id": "current", "arm": "mopd", "phase": "preflight", "kind": "cuda_oom"}
            for update in ({"arm": "offline"}, {"phase": "train"}, {"run_id": "old"}, {"kind": "ValueError"}):
                path.write_text(json.dumps({**original, **update}))
                self.assertFalse(launch.check_preflight_failures(config, "mopd", "current", since), update)
            path.write_text(json.dumps(original))
            self.assertTrue(launch.check_preflight_failures(config, "mopd", "current", since))
            os.utime(path, (since - 1, since - 1))
            self.assertFalse(launch.check_preflight_failures(config, "mopd", "current", since))

    def test_source_snapshot_tracks_code_but_not_runtime_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            here = repo / "experiment/EXP04"
            here.mkdir(parents=True)
            (repo / "calligen").mkdir()
            for path in (here / "training.py", here / "data.py", here / "run.sh", here / "config.json", repo / "calligen/multistyle.py"):
                path.write_text("initial")
            with patch.object(common, "HERE", here), patch.object(common, "REPO", repo):
                original = common.source_hashes()
                self.assertIn("calligen/multistyle.py", original)
                self.assertIn("experiment/EXP04/data.py", original)
                (here / "pipeline.json").write_text('{"status":"running"}')
                self.assertEqual(common.source_hashes(), original)
                (repo / "calligen/multistyle.py").write_text("changed")
                self.assertNotEqual(common.source_hashes(), original)

    def test_immutable_checkpoint_verification_detects_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"styles": {}, "character_file": str(root / "characters.json")}
            Path(config["character_file"]).write_text('["永"]')
            config["character_sha256"] = common.sha256(config["character_file"])
            for s in common.STYLES:
                path = root / f"{s}.pt"
                path.write_bytes(s.encode())
                config["styles"][s] = {"checkpoint": str(path), "checkpoint_sha256": common.sha256(path)}
            common.verify_teachers(config)
            Path(config["styles"]["xingshu"]["checkpoint"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "xingshu"):
                common.verify_teachers(config)

    def test_stop_rejects_reused_pid_before_signaling(self):
        stop = script_module("stop")
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            recorded = {"pid": 12345, "uid": os.getuid(), "cwd": str(common.REPO),
                        "command": str(here / "launch.py"), "start_ticks": "10", "run_id": "x"}
            (here / "process.json").write_text(json.dumps(recorded))
            actual = {k: v for k, v in recorded.items() if k != "run_id"}
            actual["start_ticks"] = "11"
            with patch.object(stop, "HERE", here), patch.object(stop, "load_config", return_value={}), \
                    patch.object(stop, "process_identity", return_value=actual), patch.object(stop.os, "kill") as kill:
                with self.assertRaisesRegex(RuntimeError, "unverified/reused PID"):
                    stop.main()
                kill.assert_not_called()
            self.assertFalse((here / "stop_requested.json").exists())

    def test_saved_student_is_loadable_by_production_runner_for_all_styles(self):
        from calligen.multistyle import build_model, sample
        from calligen.inference import ModelRunner
        from experiment.EXP04.train import save_checkpoint
        model_config = {"sample_size": 32, "in_channels": 2, "out_channels": 1,
                        "down_block_types": ["DownBlock2D"], "up_block_types": ["UpBlock2D"],
                        "block_out_channels": [8], "layers_per_block": 1, "norm_num_groups": 4,
                        "num_class_embeds": 3, "add_attention": False}
        config = common.load_config()
        config["model"] = model_config
        torch.manual_seed(42)
        model = build_model(model_config).eval().requires_grad_(False)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            provenance = {"manifest_sha256": {s: "manifest-" + s for s in common.STYLES},
                          "initial_checkpoint_sha256": "init", "teacher_baseline_sha256": "baseline"}
            from experiment.EXP01.fm import PREPROCESS
            with patch("experiment.EXP01.fm.PREPROCESS", {**PREPROCESS, "size": 32}):
                save_checkpoint(path, model, config, "mopd", "test", 1, (1.01, 1.), {}, "parameterhash", provenance)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["manifest_sha256"], provenance["manifest_sha256"])
            runner = ModelRunner(path, device="cpu")
            inputs = torch.zeros(1, 3, 32, 32)
            for i, style in enumerate(common.STYLES):
                expected = sample(model, inputs.mean(1, keepdim=True), style_ids=i, steps=32,
                                  seed=42, namespace="interactive", time_scale=1000.)
                actual = runner.predict_tensor(inputs, style=style)
                torch.testing.assert_close(actual, expected.repeat(1, 3, 1, 1))
                self.assertEqual(runner.resolve_style(config["styles"][style]["name"]), style)
            with self.assertRaises(ValueError):
                runner.predict_tensor(inputs, style="untrained")

    def test_real_four_rank_ddp_accumulation_with_detached_student_rollouts(self):
        world = 4
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            mp.spawn(ddp_worker, args=(str(Path(tmp) / "rendezvous"), tmp, world), nprocs=world, join=True)
            ranks = [torch.load(Path(tmp) / f"rank{r}.pt", weights_only=True) for r in range(world)]
            for weight in ranks[0]:
                for key in ranks[0][weight]:
                    for rank in range(1, world):
                        torch.testing.assert_close(ranks[0][weight][key], ranks[rank][weight][key])


if __name__ == "__main__":
    unittest.main()
