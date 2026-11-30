#!/usr/bin/env python3
"""Test the real UI with the current best model, without claiming final acceptance."""
import json
import os
import socket
import subprocess
import time

import requests

from fm import HERE, REPO, load_config, write_json


def main():
    config = load_config(HERE / "resolved_config.json")
    checkpoint = config["data_root"] + "/checkpoints/best.pt"
    output = HERE / "preview_demo"
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "outputs").mkdir(exist_ok=True)
    port = None
    for candidate in range(8002, 8011):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", candidate))
                port = candidate
                break
            except OSError:
                continue
    if port is None:
        raise RuntimeError("No free local preview port")
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2",
               CALLIGEN_DEVICE="cuda:0", CALLIGEN_CHECKPOINT=checkpoint,
               CALLIGEN_ROOT="/data/CalliGen_czy", PYTHONUNBUFFERED="1")
    server = None
    with (output / "server.log").open("w") as log:
        try:
            server = subprocess.Popen([str(REPO / ".venv/bin/python"), "-m", "uvicorn",
                                       "web.server.app:app", "--host", "127.0.0.1",
                                       "--port", str(port), "--workers", "1"],
                                      cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("Owned preview server exited; inspect preview_demo/server.log")
                try:
                    response = requests.get(url + "/api/health", timeout=2)
                    if response.ok:
                        health = response.json()
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Preview server did not become ready")
            if health["model_type"] != "cfm_pixel_unet" or health["sampling"]["steps"] != 32:
                raise AssertionError("Preview did not load Euler-32 FM")
            check = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "scripts/check_demo.py"),
                                    "--url", url, "--root", str(output)], cwd=REPO)
            if check.returncode:
                raise RuntimeError("Preview browser test failed")
            browser = json.loads((output / "logs/browser_check.json").read_text())
            if browser["health"]["checkpoint_sha256"] != health["checkpoint_sha256"]:
                raise AssertionError("Preview browser and API used different loaded weights")
            report = {"final_acceptance": False, "checkpoint_step": health["step"],
                      "checkpoint_sha256": health["checkpoint_sha256"], "browser": browser,
                      "physical_gpu": 2, "temporary_server_stopped_on_exit": True}
            write_json(HERE / "preview_demo_check.json", report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


if __name__ == "__main__":
    main()
