#!/usr/bin/env python3
"""Watch the actual EXP01 coordinator, then audit its finished model and UI."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

from fm import HERE, REPO, check_manifest, load_config, sha256, write_json


def process_identity(pid):
    proc = Path("/proc") / str(pid)
    try:
        stat = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        if stat[0] in ("Z", "X"):
            return None
        command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != REPO:
            return None
        if str(HERE / "launch.py") not in command:
            return None
        return {"pid": pid, "start_ticks": stat[19], "command": command}
    except (FileNotFoundError, ProcessLookupError):
        return None


def checkpoint_audit(config, run_id):
    root = Path(config["data_root"])
    pipeline = json.loads((HERE / "pipeline.json").read_text())
    summary = json.loads((HERE / "train_summary.json").read_text())
    evaluation = json.loads((HERE / "evaluation.json").read_text())
    if pipeline.get("status") != "complete" or pipeline.get("run_id") != run_id:
        raise AssertionError("The observed pipeline did not finish successfully")
    if summary.get("run_id") != run_id or summary["steps"] != config["training"]["max_steps"]:
        raise AssertionError("The expected full training run is incomplete")
    checkpoint = root / "checkpoints/best.pt"
    files = sorted(p.name for p in checkpoint.parent.iterdir())
    if files != ["best.pt"]:
        raise AssertionError(f"Unexpected model files in checkpoints/: {files}")
    digest = sha256(checkpoint)
    if summary["checkpoint_sha256"] != digest or evaluation["checkpoint_sha256"] != digest:
        raise AssertionError("Training, evaluation and checkpoint hashes disagree")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["model_type"] != "cfm_pixel_unet" or not payload["ema"]:
        raise AssertionError("The saved artifact is not the selected EMA FM model")
    if payload["model_config"] != config["model"] or payload["sampling"] != config["sampling"]:
        raise AssertionError("Saved network or sampling configuration differs from the actual run")
    if {"optimizer", "D", "G", "raw_model", "ema_model"} & payload.keys():
        raise AssertionError("Unwanted training state in the inference artifact")
    records = [json.loads(line) for line in (HERE / "train.jsonl").read_text().splitlines() if line.strip()]
    validations = [r for r in records if r.get("run_id") == run_id and r["event"] == "validation"]
    expected_count = math.ceil(summary["steps"] / config["training"]["validation_interval"])
    if len(validations) != expected_count or any(r["count"] != 425 or r["sampling_steps"] != 32 for r in validations):
        raise AssertionError("Validation coverage or fixed sampling protocol differs from the plan")
    selected = min(validations, key=lambda r: r["metrics"]["l1"])
    if not math.isclose(payload["metric"]["value"], selected["metrics"]["l1"], rel_tol=0, abs_tol=1e-10):
        raise AssertionError("Saved model does not minimize the recorded validation L1")
    if payload["step"] != selected["step"]:
        raise AssertionError("Selected checkpoint step differs from the first strict minimum")
    manifest = check_manifest(root / "data")
    if payload["manifest_sha256"] != sha256(root / "data/manifest.json"):
        raise AssertionError("The checkpoint and dataset manifest differ")
    if evaluation["test"]["count"] != 426:
        raise AssertionError("Final evaluation did not cover the complete test split")
    result = {"run_id": run_id, "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
              "checkpoint_step": payload["step"], "selected_val_l1": payload["metric"]["value"],
              "formal_steps": summary["steps"], "full_validations": len(validations),
              "test_count": evaluation["test"]["count"], "quality_pass": evaluation["quality_pass"],
              "single_inference_checkpoint": True, "font_sha256": manifest["font_sha256"]}
    del payload
    return result


def watch(config, run_state):
    run_id, pid = run_state["run_id"], run_state["pid"]
    identity = process_identity(pid)
    write_json(HERE / "finalizer_status.json", {"phase": "waiting", "run_id": run_id,
                                               "observed_process": identity})
    print("Watching coordinator", identity, flush=True)
    # A timeout or stale status file never causes a restart. Observe this exact process identity.
    while identity is not None and process_identity(pid) == identity:
        time.sleep(30)
    print("Observed coordinator has exited; auditing final artifacts", flush=True)
    report = checkpoint_audit(config, run_id)
    write_json(HERE / "finalizer_status.json", {"phase": "browser_audit", "run_id": run_id})
    port = None
    for candidate in range(8001, 8011):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", candidate))
                port = candidate
                break
            except OSError:
                continue
    if port is None:
        raise RuntimeError("No free localhost port in 8001..8010 for the owned audit server")
    command = [str(REPO / ".venv/bin/python"), str(HERE / "audit_demo.py"), "--start-server",
               "--config", str(HERE / "resolved_config.json"),
               "--url", f"http://127.0.0.1:{port}"]
    completed = subprocess.run(command, cwd=REPO)
    if completed.returncode:
        raise RuntimeError("Final browser audit failed; inspect finalizer.log and demo/server.log")
    report["browser_audit"] = json.loads((HERE / "demo_audit.json").read_text())
    report["automatic_audit_pass"] = True
    report["manual_visual_review_pending"] = True
    write_json(HERE / "completion_audit.json", report)
    write_json(HERE / "finalizer_status.json", {"phase": "automatic_audit_complete", "run_id": run_id,
                                               "quality_pass": report["quality_pass"],
                                               "manual_visual_review_pending": True})
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load_config(HERE / "resolved_config.json")
    run_state = json.loads((HERE / "training_process.json").read_text())
    lock = None
    if args.lock_fd is None:
        lock = (HERE / "finalizer.lock").open("a")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The EXP01 finalizer is already running")
        fd = lock.fileno()
    else:
        fd = args.lock_fd
    try:
        if args.background:
            with (HERE / "finalizer.log").open("a") as stream:
                process = subprocess.Popen([str(REPO / ".venv/bin/python"), str(HERE / "finalize.py"),
                                           "--lock-fd", str(fd)], cwd=REPO, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(fd,))
            state = {"pid": process.pid, "run_id": run_state["run_id"], "coordinator_pid": run_state["pid"],
                     "started_at": datetime.now(timezone.utc).isoformat()}
            write_json(HERE / "finalizer_process.json", state)
            print(json.dumps(state, indent=2))
        else:
            watch(config, run_state)
    except BaseException as error:
        write_json(HERE / "finalizer_status.json", {"phase": "failed", "error": str(error),
                                                   "run_id": run_state["run_id"]})
        raise
    finally:
        if lock is not None:
            lock.close()
        elif args.lock_fd is not None:
            os.close(args.lock_fd)


if __name__ == "__main__":
    main()
