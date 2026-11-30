#!/usr/bin/env python3
"""Check EXP02 consistency weights through the public launcher, HTTP and Chromium."""
import argparse
import base64
from io import BytesIO
import json
import os
import socket
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
import requests

from common import HERE, REPO, checkpoint_path, load_config, sha256, write_json


def generate(url, image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    response = requests.post(url + "/api/generate-font", json={"image": "data:image/png;base64," +
        base64.b64encode(buffer.getvalue()).decode(), "style": "wenkai", "mode": "drawing"}, timeout=120)
    response.raise_for_status()
    raw = base64.b64decode(response.json()["generatedImageUrl"].split(",", 1)[1])
    with Image.open(BytesIO(raw)) as image:
        result = image.convert("L")
    if result.size != (512, 512):
        raise AssertionError("Unexpected output dimensions")
    return result, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "resolved_config.json"))
    args = parser.parse_args()
    config = load_config(args.config)
    evaluation = json.loads((HERE / "evaluation.json").read_text())
    checkpoint = checkpoint_path(config, "consistency")
    expected = sha256(checkpoint)
    if evaluation["arms"]["consistency"]["checkpoint_sha256"] != expected:
        raise AssertionError("Evaluation and demo checkpoints differ")
    output = HERE / "demo"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "outputs").mkdir(exist_ok=True)
    port = None
    for candidate in range(8001, 8011):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
                port = candidate
                break
            except OSError:
                continue
    if port is None:
        raise RuntimeError("No free localhost audit port; no other service was stopped")
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(EXP02_PORT=str(port), EXP02_ARM="consistency", EXP02_CONFIG=str(args.config))
    server = None
    with (output / "server.log").open("w") as stream:
        try:
            server = subprocess.Popen(["bash", str(HERE / "serve.sh")], cwd=REPO, env=env,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("Owned demo server exited")
                try:
                    response = requests.get(url + "/api/health", timeout=2)
                    if response.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Owned server startup timed out")
            health = response.json()
            if (health["checkpoint_sha256"] != expected or health["model_type"] != "cfm_pixel_unet"
                    or health["sampling"]["steps"] != 32):
                raise AssertionError("API served a different model")
            with Image.open(REPO / "inference_skeleton/永.jpg") as image:
                original = image.convert("RGB")
            edited = original.copy()
            sx, sy = edited.width / 512, edited.height / 512
            ImageDraw.Draw(edited).line((60 * sx, 440 * sy, 200 * sx, 440 * sy), fill="black", width=max(1, round(3 * sx)))
            first, raw = generate(url, original)
            _, repeat = generate(url, original)
            changed, _ = generate(url, edited)
            if raw != repeat:
                raise AssertionError("Fixed input/seed failed reproducibility")
            difference = np.abs(np.asarray(first, dtype=float) - np.asarray(changed, dtype=float)) / 255
            if not difference.any():
                raise AssertionError("Edited skeleton was ignored")
            sheet = Image.new("RGB", (1024, 1024), "white")
            for image, xy in ((original, (0, 0)), (first, (512, 0)), (edited, (0, 512)), (changed, (512, 512))):
                sheet.paste(image.convert("RGB").resize((512, 512)), xy)
            sheet.save(output / "condition_response.png")
            subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "scripts/check_demo.py"),
                            "--url", url, "--root", str(output)], cwd=REPO, check=True)
            browser = json.loads((output / "logs/browser_check.json").read_text())
            if browser["health"]["checkpoint_sha256"] != expected or sha256(checkpoint) != expected:
                raise AssertionError("Browser and selected artifact disagree")
            report = {"run_id": evaluation["run_id"], "arm": "consistency", "checkpoint_sha256": expected,
                "health": health, "same_input_same_seed_reproduced": True,
                "edited_output_l1": float(difference.mean()), "edited_changed_pixels": int(np.count_nonzero(difference)),
                "browser": browser, "download_sha256": sha256(output / "outputs/browser_download.png"),
                "physical_gpu": 2, "temporary_server_stopped_on_exit": True}
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
    write_json(HERE / "demo_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
