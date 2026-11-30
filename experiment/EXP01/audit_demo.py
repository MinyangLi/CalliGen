#!/usr/bin/env python3
"""Audit the selected FM model through HTTP and a real Chromium browser."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw
import requests

from fm import HERE, REPO, load_config, sha256, write_json


def data_url(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def generate(url, image):
    response = requests.post(url + "/api/generate-font", json={"image": data_url(image),
                             "style": "wenkai", "mode": "drawing"}, timeout=120)
    response.raise_for_status()
    raw = base64.b64decode(response.json()["generatedImageUrl"].split(",", 1)[1])
    with Image.open(BytesIO(raw)) as opened:
        result = opened.convert("L")
    if result.size != (512, 512):
        raise AssertionError("Unexpected HTTP output dimensions")
    return result, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--start-server", action="store_true", help="Start and stop an owned temporary demo server")
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = Path(config["data_root"]) / "checkpoints/best.pt"
    expected_hash = sha256(checkpoint)
    evaluation = json.loads((HERE / "evaluation.json").read_text())
    training = json.loads((HERE / "train_summary.json").read_text())
    if training["steps"] != config["training"]["max_steps"]:
        raise AssertionError("Formal training is incomplete")
    if evaluation["checkpoint_sha256"] != expected_hash or training["checkpoint_sha256"] != expected_hash:
        raise AssertionError("Final training/evaluation/checkpoint hashes disagree")
    output = HERE / "demo"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "outputs").mkdir(exist_ok=True)
    server, server_log = None, None
    try:
        if args.start_server:
            endpoint = urlsplit(args.url)
            if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
                raise ValueError("Owned test servers must bind to localhost over HTTP")
            port = endpoint.port or 8001
            # Refuse occupied ports; never stop or reuse another server without checking its identity.
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES="2", CUDA_DEVICE_ORDER="PCI_BUS_ID", CALLIGEN_DEVICE="cuda:0",
                       CALLIGEN_CHECKPOINT=str(checkpoint), CALLIGEN_ROOT="/data/CalliGen_czy")
            server_log = (output / "server.log").open("w")
            server = subprocess.Popen([str(REPO / ".venv/bin/python"), "-m", "uvicorn", "web.server.app:app",
                                       "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
                                      cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                      stdout=server_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("Owned demo server exited; inspect demo/server.log")
                try:
                    if requests.get(args.url + "/api/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Demo server startup timed out")
        response = requests.get(args.url + "/api/health", timeout=10)
        response.raise_for_status()
        health = response.json()
        if (health["checkpoint_sha256"] != expected_hash or health["model_type"] != "cfm_pixel_unet"
                or health["sampling"]["steps"] != 32):
            raise AssertionError("The API is not serving the selected Euler-32 FM checkpoint")
        with Image.open(REPO / "inference_skeleton/永.jpg") as source:
            original = source.convert("RGB")
        edited = original.copy()
        # Paint a new, isolated horizontal stroke in a blank area without changing RNG seed.
        scale_x, scale_y = edited.width / 512, edited.height / 512
        ImageDraw.Draw(edited).line((60 * scale_x, 440 * scale_y, 200 * scale_x, 440 * scale_y),
                                    fill="black", width=max(1, round(3 * scale_x)))
        first, first_raw = generate(args.url, original)
        repeat, repeat_raw = generate(args.url, original)
        changed, _ = generate(args.url, edited)
        if first_raw != repeat_raw:
            raise AssertionError("Same skeleton and fixed seed did not reproduce the same PNG")
        latency = []
        for _ in range(10):
            tick = time.perf_counter()
            _, raw = generate(args.url, original)
            latency.append(time.perf_counter() - tick)
            if raw != first_raw:
                raise AssertionError("Repeated HTTP generation changed despite fixed input and seed")
        difference = np.abs(np.asarray(first, dtype=np.float32) - np.asarray(changed, dtype=np.float32)) / 255
        if not difference.any():
            raise AssertionError("The model completely ignored a changed skeleton")
        sheet = Image.new("RGB", (1024, 1024), "white")
        sheet.paste(original.resize((512, 512)), (0, 0))
        sheet.paste(first.convert("RGB"), (512, 0))
        sheet.paste(edited.resize((512, 512)), (0, 512))
        sheet.paste(changed.convert("RGB"), (512, 512))
        sheet.save(output / "condition_response.png")
        check = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "scripts/check_demo.py"),
                                "--url", args.url, "--root", str(output)], cwd=REPO)
        if check.returncode:
            raise RuntimeError("Actual browser generation/drawing/download audit failed")
        browser = json.loads((output / "logs/browser_check.json").read_text())
        if browser["health"]["checkpoint_sha256"] != expected_hash:
            raise AssertionError("Browser tested a different checkpoint")
        if sha256(checkpoint) != expected_hash:
            raise AssertionError("Checkpoint changed during final audit")
        report = {"checkpoint_sha256": expected_hash, "health": health,
                  "same_input_same_seed_reproduced": True,
                  "edited_skeleton_output_l1": float(difference.mean()),
                  "edited_skeleton_changed_pixels": int(np.count_nonzero(difference)),
                  "condition_response_image": str(output / "condition_response.png"),
                  "http_latency_seconds": {"p50": float(np.percentile(latency, 50)),
                                           "p95": float(np.percentile(latency, 95)), "requests": 10,
                                           "scope": "local HTTP request, preprocessing, ODE, PNG encoding and client decode"},
                  "download_sha256": sha256(output / "outputs/browser_download.png"),
                  "browser": browser, "quality_pass": evaluation["quality_pass"],
                  "temporary_server_stopped_on_exit": bool(args.start_server)}
        write_json(HERE / "demo_audit.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
        if server_log is not None:
            server_log.close()


if __name__ == "__main__":
    main()
