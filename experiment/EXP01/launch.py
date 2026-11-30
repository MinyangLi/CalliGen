#!/usr/bin/env python3
"""Lock, detach, prepare, preflight, train, and evaluate EXP01 on physical GPUs 2,3."""
import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from fm import HERE, REPO, load_config, write_json

PYTHON = REPO / ".venv/bin/python"


def run(command, env):
    print("RUN", "Python CUDA verification" if "-c" in command else " ".join(map(str, command)), flush=True)
    return subprocess.run([str(x) for x in command], cwd=REPO, env=env).returncode


def prepare_environment(config):
    env = os.environ.copy()
    root = Path(config["data_root"])
    env.update(CUDA_VISIBLE_DEVICES="2,3", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4",
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               HF_HOME=str(root / "cache/huggingface"), TORCH_HOME=str(root / "cache/torch"),
               XDG_CACHE_HOME=str(root / "cache"))
    return env


def precheck(config):
    if importlib.metadata.version("diffusers") != "0.35.1":
        raise RuntimeError("Install EXP01/requirements.txt in the project .venv first")
    root = Path(config["data_root"])
    if (root / "checkpoints/best.pt").exists():
        raise FileExistsError(f"Preserving {root / 'checkpoints/best.pt'}; no automatic restart or overwrite")
    for index in (2, 3):
        result = subprocess.check_output(["nvidia-smi", "-i", str(index),
                  "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
        uuid, memory, utilization = [part.strip() for part in result.split(",")]
        print(f"Physical GPU {index}: {uuid}, memory={memory} MiB, utilization={utilization}%", flush=True)
        if int(memory) > 1024 or int(utilization) > 5:
            raise RuntimeError(f"GPU {index} is occupied; no other processes will be stopped")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 20 * 1024 ** 3:
        raise RuntimeError("Less than 20 GiB free on the data disk")
    # Execute this in a clean process with the same CUDA visibility as training.
    code = """import subprocess, torch
from diffusers import UNet2DModel
assert torch.cuda.device_count() == 2 and torch.cuda.is_bf16_supported()
for logical, physical in enumerate((2,3)):
    expected = subprocess.check_output(['nvidia-smi','-i',str(physical),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    actual = str(torch.cuda.get_device_properties(logical).uuid)
    if actual.removeprefix('GPU-').lower() != expected.removeprefix('GPU-').lower():
        raise RuntimeError(f'GPU mapping mismatch: {logical}: {actual} != {expected}')
print('CUDA, BF16, diffusers and physical GPU mapping verified')
"""
    if run([PYTHON, "-c", code], prepare_environment(config)):
        raise RuntimeError("Dependency or CUDA verification failed")


def worker(args, config, run_id):
    env = prepare_environment(config)
    env["EXP01_RUN_ID"] = run_id
    # Also apply cache locations to imports/downloads in this coordinator.
    os.environ.update(env)
    stage = "precheck"
    def state(phase):
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "running", "phase": phase})
    try:
        state(stage)
        precheck(config)
        resolved = HERE / "resolved_config.json"
        write_json(resolved, config)
        stage = "prepare"
        state(stage)
        if run([PYTHON, HERE / "prepare.py", "--config", resolved], env):
            raise RuntimeError("Dataset preparation failed; training was not started")
        if args.prepare_only:
            write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "data_ready", "phase": stage})
            return
        stage = "preflight"
        state(stage)
        initial_batch = config["training"]["batch_per_gpu"]
        selected = None
        for batch, accumulation in ((8, 1), (4, 2), (2, 4), (1, 8)):
            if batch > initial_batch:
                continue
            command = [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                       "--monitor-interval=1", HERE / "train.py", "--config", resolved,
                       "--preflight", "--batch-per-gpu", batch, "--gradient-accumulation", accumulation]
            result = run(command, env)
            if result == 0:
                selected = (batch, accumulation)
                break
            failures = [json.loads(p.read_text()) for p in (HERE / "failures").glob("preflight_rank*.json")]
            oom = any(row.get("run_id") == run_id and row.get("batch_per_gpu") == batch
                      and row.get("kind") == "cuda_oom" for row in failures)
            if not oom:
                raise RuntimeError("Preflight failed for a reason other than CUDA OOM; see failures/")
            print(f"Preflight OOM at batch {batch}; retry smaller microbatch, preserving global batch 16", flush=True)
        if selected is None:
            raise RuntimeError("Preflight OOM even at one image per GPU")
        config["training"]["batch_per_gpu"], config["training"]["gradient_accumulation"] = selected
        write_json(resolved, config)
        if args.preflight_only:
            write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "preflight_complete", "phase": stage})
            return
        stage = "train"
        state(stage)
        command = [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                   "--monitor-interval=1", HERE / "train.py", "--config", resolved,
                   "--batch-per-gpu", selected[0], "--gradient-accumulation", selected[1]]
        if run(command, env):
            raise RuntimeError("Training failed; existing best checkpoint was preserved")
        stage = "evaluate"
        state(stage)
        if run([PYTHON, HERE / "evaluate.py", "--config", resolved, "--batch", selected[0]], env):
            raise RuntimeError("Training completed, but final evaluation failed")
        report = json.loads((HERE / "evaluation.json").read_text())
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "complete", "phase": "evaluate",
                   "quality_pass": report["quality_pass"], "checkpoint_sha256": report["checkpoint_sha256"]})
        print("Training and evaluation completed. See EXP01/evaluation.json", flush=True)
    except BaseException as error:
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "failed", "phase": stage,
                   "error": str(error), "exception": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--background", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load_config(args.config)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}"
    lock = None
    if args.lock_fd is None:
        lock = (HERE / "run.lock").open("a")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("EXP01 is already running (run.lock is held)")
        lock_fd = lock.fileno()
    else:
        lock_fd = args.lock_fd
    try:
        if args.background:
            command = [str(PYTHON), str(HERE / "launch.py"), "--config", str(args.config.resolve()),
                       "--lock-fd", str(lock_fd), "--run-id", run_id]
            if args.preflight_only:
                command.append("--preflight-only")
            if args.prepare_only:
                command.append("--prepare-only")
            with (HERE / "console.log").open("a") as stream:
                process = subprocess.Popen(command, cwd=REPO, env=prepare_environment(config),
                                           stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(lock_fd,))
            state = {"pid": process.pid, "pgid": process.pid, "run_id": run_id,
                     "physical_gpus": [2, 3], "command": command, "console": str(HERE / "console.log"),
                     "checkpoint": str(Path(config["data_root"]) / "checkpoints/best.pt"),
                     "started_at": datetime.now(timezone.utc).isoformat()}
            write_json(HERE / "training_process.json", state)
            print(json.dumps(state, ensure_ascii=False, indent=2))
        else:
            worker(args, config, run_id)
    finally:
        if lock is not None:
            lock.close()
        elif args.lock_fd is not None:
            os.close(args.lock_fd)


if __name__ == "__main__":
    main()
