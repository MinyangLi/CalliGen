#!/usr/bin/env python3
"""Detached EXP02 pipeline: integrity -> preflight -> paired training -> evaluation -> UI."""
import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import torch

from common import (ARMS, HERE, REPO, checkpoint_path, load_config, sha256,
                    source_hashes, verify_sources, write_json)

PYTHON = REPO / ".venv/bin/python"


def environment(config):
    env = os.environ.copy()
    root = Path(config["data_root"])
    env.update(CUDA_VISIBLE_DEVICES="2,3", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1",
        HF_HOME=str(root / "cache/huggingface"), TORCH_HOME=str(root / "cache/torch"),
        XDG_CACHE_HOME=str(root / "cache"), MPLCONFIGDIR=str(root / "cache/matplotlib"))
    return env


def run(command, env):
    print("RUN", " ".join(map(str, command)), flush=True)
    return subprocess.run([str(x) for x in command], cwd=REPO, env=env).returncode


def precheck(config, env):
    if importlib.metadata.version("diffusers") != "0.35.1":
        raise RuntimeError("EXP02 reuses the project's pinned diffusers0.35.1 environment")
    if any(checkpoint_path(config, arm).exists() for arm in ARMS):
        raise FileExistsError("EXP02 checkpoint exists; refusing to overwrite a previous run")
    gpu_rows = []
    for index in (2, 3):
        row = subprocess.check_output(["nvidia-smi", "-i", str(index),
            "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
        uuid, memory, utilization = [s.strip() for s in row.split(",")]
        if int(memory) > 1024 or int(utilization) > 5:
            raise RuntimeError(f"GPU{index} is occupied; no other task was stopped")
        gpu_rows.append({"physical_gpu": index, "uuid": uuid})
    root = Path(config["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 10 * 1024 ** 3:
        raise RuntimeError("Need10GiB free on the data disk")
    integrity = verify_sources(config, full_data=True)
    write_json(HERE / "input_integrity.json", integrity)
    write_json(HERE / "gpu_mapping.json", gpu_rows)
    code = """import subprocess,torch
assert torch.cuda.device_count()==2 and torch.cuda.is_bf16_supported()
for logical,physical in enumerate((2,3)):
 expected=subprocess.check_output(['nvidia-smi','-i',str(physical),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 actual=str(torch.cuda.get_device_properties(logical).uuid)
 assert actual.removeprefix('GPU-').lower()==expected.removeprefix('GPU-').lower(),(logical,actual,expected)
print('Physical GPU2,3 mapping and BF16 verified')
"""
    if run([PYTHON, "-c", code], env):
        raise RuntimeError("CUDA mapping check failed")


def completion_audit(config, run_id):
    summary = json.loads((HERE / "train_summary.json").read_text())
    evaluation = json.loads((HERE / "evaluation.json").read_text())
    demo = json.loads((HERE / "demo_audit.json").read_text())
    recorded_sources = json.loads((HERE / "train_config.json").read_text())["sources_sha256"]
    if source_hashes() != recorded_sources:
        raise AssertionError("Experiment source files changed during training")
    if any(r["run_id"] != run_id for r in (summary, evaluation, demo)):
        raise AssertionError("Final artifacts come from different runs")
    steps = set(summary["steps_per_arm"].values())
    if len(steps) != 1 or not summary["extractor_unchanged_all_ranks"]:
        raise AssertionError("Unequal budgets or mutable extractor")
    actual_steps = next(iter(steps))
    rows = [json.loads(s) for s in (HERE / "train.jsonl").read_text().splitlines() if s.strip()]
    rows = [r for r in rows if r["run_id"] == run_id]
    if summary["reason"] == "joint_plateau":
        stops = [r for r in rows if r["event"] == "early_stop"]
        if len(stops) != 1 or any(v < config["early_stopping"]["patience"] for v in stops[0]["stale_validations"].values()):
            raise AssertionError("Early-stop gate was not met for both arms")
    elif actual_steps != config["training"]["max_steps"]:
        raise AssertionError("Incomplete run without an authorized early-stop reason")
    arm_audits = {}
    for arm in ARMS:
        path = checkpoint_path(config, arm)
        if sorted(p.name for p in path.parent.iterdir()) != ["best.pt"]:
            raise AssertionError("More than one checkpoint in an arm")
        candidates = [r for r in rows if r["event"] in ("baseline", "validation") and r["arm"] == arm]
        selected = min(candidates, key=lambda r: r["metrics"]["l1"])
        validations = [r for r in candidates if r["event"] == "validation"]
        if (len(validations) != math.ceil(actual_steps / config["training"]["validation_interval"])
                or any(r["count"] != 425 or r["sampling_steps"] != 32 for r in candidates)):
            raise AssertionError("Incomplete validation protocol")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        digest = sha256(path)
        if (payload["step"] != selected["step"] or not payload["ema"]
                or payload["model_type"] != "cfm_pixel_unet"
                or payload["model_config"] != config["model"]
                or payload["sampling"] != config["sampling"]
                or payload["manifest_sha256"] != config["manifest_sha256"]
                or abs(payload["metric"]["value"] - selected["metrics"]["l1"]) > 1e-12):
            raise AssertionError("Saved model is not the strict minimum validation EMA")
        if {"optimizer", "D", "G", "raw_model", "ema_model"} & payload.keys():
            raise AssertionError("Extra training state was saved")
        if not all(torch.isfinite(t).all().item() for t in payload["model"].values()):
            raise AssertionError("Non-finite saved weights")
        if (summary["checkpoints"][arm]["sha256"] != digest
                or evaluation["arms"][arm]["checkpoint_sha256"] != digest
                or evaluation["arms"][arm]["test"]["count"] != 426):
            raise AssertionError("Training, held-out test and checkpoint do not match")
        if arm == "consistency" and demo["checkpoint_sha256"] != digest:
            raise AssertionError("Browser used another checkpoint")
        arm_audits[arm] = {"path": str(path), "sha256": digest, "best_step": payload["step"],
                           "best_val_l1": payload["metric"]["value"], "all_weights_finite": True,
                           "single_inference_checkpoint": True}
        del payload
    return {"run_id": run_id, "completed_at": datetime.now(timezone.utc).isoformat(),
            "steps_per_arm": summary["steps_per_arm"], "reason": summary["reason"], "arms": arm_audits,
            "final_source_integrity": verify_sources(config, full_data=True),
            "automatic_audit_pass": True, "quality_pass": evaluation["quality_pass"],
            "manual_visual_review_pending": True}


def worker(config, run_id, preflight_only=False):
    env = environment(config)
    env["EXP02_RUN_ID"] = run_id
    os.environ.update(env)
    phase = "precheck"
    def state():
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "running", "phase": phase})
    try:
        state()
        precheck(config, env)
        resolved = HERE / "resolved_config.json"
        write_json(resolved, config)
        phase = "preflight"
        state()
        selected = None
        for batch in (8, 4, 2, 1):
            if batch > config["training"]["batch_per_gpu"]:
                continue
            command = [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                "--monitor-interval=1", HERE / "train.py", "--config", resolved,
                "--preflight", "--batch-per-gpu", batch]
            result = run(command, env)
            if result == 0:
                selected = batch
                break
            failures = [json.loads(p.read_text()) for p in (HERE / "failures").glob("preflight_rank*.json")]
            if not any(r.get("run_id") == run_id and r.get("batch_per_gpu") == batch
                       and r["kind"] == "cuda_oom" for r in failures):
                raise RuntimeError("Preflight failed for a non-OOM reason")
            print("CUDA OOM; reduce microbatch, keeping global batch16 and paired budgets", flush=True)
        if selected is None:
            raise RuntimeError("Preflight failed even at microbatch1")
        config["training"]["batch_per_gpu"] = selected
        config["training"]["gradient_accumulation"] = 8 // selected
        write_json(resolved, config)
        if preflight_only:
            write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "preflight_complete", "phase": phase})
            return
        phase = "train"
        state()
        if run([PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                "--monitor-interval=1", HERE / "train.py", "--config", resolved,
                "--batch-per-gpu", selected], env):
            raise RuntimeError("Training failed; existing weights were preserved, no automatic restart")
        phase = "evaluate"
        state()
        if run([PYTHON, HERE / "evaluate.py", "--config", resolved], env):
            raise RuntimeError("Final paired evaluation failed")
        phase = "browser_audit"
        state()
        if run([PYTHON, HERE / "demo.py", "--config", resolved], env):
            raise RuntimeError("Final real-model browser audit failed")
        phase = "completion_audit"
        state()
        audit = completion_audit(config, run_id)
        write_json(HERE / "completion_audit.json", audit)
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "complete", "phase": phase,
            "quality_pass": audit["quality_pass"], "manual_visual_review_pending": True})
        print("EXP02 training, held-out tests and real browser audit completed", flush=True)
    except BaseException as error:
        write_json(HERE / "pipeline.json", {"run_id": run_id, "status": "failed", "phase": phase,
                   "exception": type(error).__name__, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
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
            raise SystemExit("EXP02 is already running")
        fd = lock.fileno()
    else:
        fd = args.lock_fd
    try:
        if args.background:
            command = [str(PYTHON), str(HERE / "launch.py"), "--config", str(args.config.resolve()),
                       "--run-id", run_id, "--lock-fd", str(fd)]
            if args.preflight_only:
                command.append("--preflight-only")
            with (HERE / "console.log").open("a") as stream:
                process = subprocess.Popen(command, cwd=REPO, env=environment(config), stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(fd,))
            stat = (Path("/proc") / str(process.pid) / "stat").read_text().rsplit(") ", 1)[1].split()
            record = {"pid": process.pid, "pgid": process.pid, "start_ticks": stat[19], "run_id": run_id,
                      "physical_gpus": [2, 3], "command": command, "initial_sha256": config["initial_sha256"],
                      "checkpoints": {arm: str(checkpoint_path(config, arm)) for arm in ARMS},
                      "started_at": datetime.now(timezone.utc).isoformat()}
            write_json(HERE / "training_process.json", record)
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            worker(config, run_id, args.preflight_only)
    finally:
        if lock is not None:
            lock.close()
        elif args.lock_fd is not None:
            os.close(args.lock_fd)


if __name__ == "__main__":
    main()
