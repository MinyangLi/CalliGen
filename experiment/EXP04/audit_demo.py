#!/usr/bin/env python3
"""Audit a completed EXP04 student in an owned GPU-0 HTTP/Chromium service."""
import argparse
import base64
from contextlib import asynccontextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
from PIL import Image, ImageDraw
import requests

from experiment.EXP04.common import (ARMS, STYLES, checkpoint_path, load_config,
                                      now, save_json, sha256)

PORT = 8004
URL = f"http://127.0.0.1:{PORT}"


def data_url(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def read_generated(payload, style):
    if payload.get("style") != style:
        raise AssertionError("Generated response has the wrong canonical style")
    value = payload["generatedImageUrl"]
    if not value.startswith("data:image/png;base64,"):
        raise AssertionError("Expected a PNG data URL")
    raw = base64.b64decode(value.split(",", 1)[1], validate=True)
    with Image.open(BytesIO(raw)) as opened:
        if opened.format != "PNG" or opened.size != (512, 512):
            raise AssertionError("Expected a 512-square PNG")
        result = opened.convert("L")
    if np.count_nonzero(np.asarray(result) < 128) <= 100:
        raise AssertionError("Generated image has no substantial foreground")
    return result, raw


def generate(url, image, style):
    response = requests.post(url + "/api/generate-font", json={
        "image": data_url(image), "style": style, "mode": "drawing"}, timeout=120)
    response.raise_for_status()
    return read_generated(response.json(), style)


def completed_inputs(config, arm):
    """Gate all GPU/server work on completed training and full final evaluation."""
    checkpoint = checkpoint_path(config, arm)
    log = Path(config["log_dir"]) / arm
    summary = json.loads((log / "train_summary.json").read_text())
    evaluation = json.loads((log / "evaluation.json").read_text())
    expected_hash = sha256(checkpoint)
    if (summary.get("arm") != arm or summary.get("phase") != "train"
            or summary.get("reason") != "fixed_budget"
            or summary.get("steps") != config["training"]["arm_steps"]):
        raise AssertionError("Formal training is incomplete; no demo server was started")
    if Path(summary.get("checkpoint") or "").resolve() != checkpoint.resolve():
        raise AssertionError("Training summary points to a different checkpoint")
    if (evaluation.get("arm") != arm or evaluation.get("checkpoint_sha256") != expected_hash
            or evaluation.get("step") != summary.get("best_step")):
        raise AssertionError("Training, evaluation and selected checkpoint disagree")
    if set(evaluation.get("styles", {})) != set(STYLES):
        raise AssertionError("All three styles require final evaluation")
    for style in STYLES:
        for split, count in (("val", 425), ("test", 426)):
            result = evaluation["styles"][style].get(split, {})
            if result.get("count") != count or result.get("sampling_steps") != 32:
                raise AssertionError(f"Incomplete {style}/{split} evaluation")
    if not all(key in evaluation for key in ("cross_probe", "examples", "seconds", "retention_pass")):
        raise AssertionError("Final evaluation has not finished writing its report")
    return checkpoint, expected_hash, evaluation


def build_frontend(output):
    frontend = REPO / "web/frontend"
    sources = sorted([*list((frontend / "src").rglob("*.tsx")),
                      *list((frontend / "src").rglob("*.ts")),
                      *list((frontend / "src").rglob("*.css")),
                      frontend / "package.json", frontend / "package-lock.json"])
    hashes = {str(path.relative_to(REPO)): sha256(path) for path in sources}
    with (output / "frontend_build.log").open("w") as stream:
        subprocess.run(["npm", "run", "build"], cwd=frontend, check=True,
                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    if hashes != {str(path.relative_to(REPO)): sha256(path) for path in sources}:
        raise AssertionError("Frontend sources changed while building")
    build = frontend / "dist"
    assets = {"/calligen": sha256(build / "index.html")}
    for path in sorted((build / "assets").iterdir()):
        if path.is_file():
            assets["/assets/" + path.name] = sha256(path)
    if len(assets) < 2:
        raise AssertionError("Frontend build produced no assets")
    return {"source_sha256": hashes, "served_asset_sha256": assets}


def verify_served_frontend(url, build):
    for endpoint, expected in build["served_asset_sha256"].items():
        response = requests.get(url + endpoint, timeout=15)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise AssertionError("Browser server is serving a different frontend build")


def serve_child(checkpoint, runtime_path, socket_fd):
    """Temporary audit-only instrumentation; production endpoints stay unchanged."""
    import importlib
    import torch
    import uvicorn

    checkpoint = checkpoint.resolve()
    runtime = {"pid": os.getpid(), "checkpoint": str(checkpoint),
               "checkpoint_loads": [], "denied_checkpoint_loads": [],
               "model_runner_instances": 0, "generation_requests": 0,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "torch_load_policy": "only the selected student checkpoint is permitted"}
    original_load = torch.load

    def student_only_load(source, *args, **kwargs):
        name = source if isinstance(source, (str, os.PathLike)) else getattr(source, "name", None)
        if name is None or Path(name).resolve() != checkpoint:
            runtime["denied_checkpoint_loads"].append(str(name))
            raise RuntimeError("Audit server attempted to load weights other than its student")
        runtime["checkpoint_loads"].append(str(checkpoint))
        return original_load(source, *args, **kwargs)

    torch.load = student_only_load
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
            raise AssertionError("The audit service must expose only physical GPU 0")
        expected_uuid = subprocess.check_output([
            "nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if actual_uuid.removeprefix("GPU-").lower() != expected_uuid.removeprefix("GPU-").lower():
            raise AssertionError("CUDA device 0 does not map to physical GPU 0")
        runtime["gpu_uuid"] = expected_uuid
        module = importlib.import_module("web.server.app")
        base_runner = module.ModelRunner

        class AuditedRunner(base_runner):
            def __init__(self, *args, **kwargs):
                runtime["model_runner_instances"] += 1
                if runtime["model_runner_instances"] != 1:
                    raise AssertionError("Audit server constructed multiple model runners")
                super().__init__(*args, **kwargs)
                runtime.update(model_type=self.model_type, checkpoint_sha256=self.sha256,
                    model_object_id=id(self.model), parameter_count=sum(p.numel() for p in self.model.parameters()),
                    num_class_embeds=self.model.config.num_class_embeds,
                    model_parameters_frozen=all(not p.requires_grad for p in self.model.parameters()))
                save_json(runtime_path, runtime)

            def generate(self, *args, **kwargs):
                result = super().generate(*args, **kwargs)
                runtime["generation_requests"] += 1
                runtime["resident_gpu_gib"] = torch.cuda.memory_allocated(0) / 1024 ** 3
                runtime["peak_gpu_gib"] = torch.cuda.max_memory_allocated(0) / 1024 ** 3
                return result

        module.ModelRunner = AuditedRunner
        application = module.create_app(checkpoint=str(checkpoint), device="cuda:0")
        original_lifespan = application.router.lifespan_context

        @asynccontextmanager
        async def audited_lifespan(app):
            async with original_lifespan(app):
                yield
            # Uvicorn may re-raise SIGTERM after shutdown, so persist evidence
            # during lifespan teardown rather than relying on code after run().
            runtime["server_shutdown_completed"] = True
            save_json(runtime_path, runtime)

        application.router.lifespan_context = audited_lifespan
        server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=PORT, workers=1))
        with socket.socket(fileno=socket_fd) as inherited:
            server.run(sockets=[inherited])
        runtime["server_shutdown_completed"] = True
    finally:
        torch.load = original_load
        save_json(runtime_path, runtime)


def api_audit(url, output, expected_hash, sampling):
    response = requests.get(url + "/api/health", timeout=10)
    response.raise_for_status()
    health = response.json()
    if (health.get("checkpoint_sha256") != expected_hash
            or health.get("model_type") != "cfm_pixel_unet_multistyle"
            or health.get("sampling") != sampling or health.get("styles") != list(STYLES)):
        raise AssertionError("API is not serving the selected three-style Euler32 student")
    response = requests.get(url + "/api/styles", timeout=10)
    response.raise_for_status()
    styles = response.json()["styles"]
    if [style["id"] for style in styles] != list(STYLES):
        raise AssertionError("API did not expose the three checkpoint styles")
    with Image.open(REPO / "inference_skeleton/永.jpg") as opened:
        original = opened.convert("RGB")
    invalid = requests.post(url + "/api/generate-font", json={
        "image": data_url(original), "style": "untrained-style", "mode": "drawing"}, timeout=10)
    if invalid.status_code != 400:
        raise AssertionError("Unknown font must return HTTP 400")
    images, raws = {}, {}
    order = ("wenkai", "caoshu", "xingshu", "wenkai")
    for style in order:
        image, raw = generate(url, original, style)
        if style in raws and raws[style] != raw:
            raise AssertionError("Interleaved font selection changed deterministic output")
        images[style], raws[style] = image, raw
        image.save(output / f"api_{style}.png")
    if len(set(raws.values())) != 3:
        raise AssertionError("The model did not respond to all three style labels")
    edited = original.copy()
    sx, sy = edited.width / 512, edited.height / 512
    ImageDraw.Draw(edited).line((60 * sx, 440 * sy, 200 * sx, 440 * sy),
                               fill="black", width=max(1, round(3 * sx)))
    changed, _ = generate(url, edited, "wenkai")
    difference = np.abs(np.asarray(images["wenkai"], dtype=np.float32)
                        - np.asarray(changed, dtype=np.float32)) / 255
    if not difference.any():
        raise AssertionError("The student ignored a changed skeleton")
    sheet = Image.new("RGB", (1024, 1024), "white")
    for image, position in ((original, (0, 0)), (images["wenkai"], (512, 0)),
                            (edited, (0, 512)), (changed, (512, 512))):
        sheet.paste(image.convert("RGB").resize((512, 512)), position)
    sheet.save(output / "condition_response.png")
    latency = []
    for _ in range(10):
        started = time.perf_counter()
        _, raw = generate(url, original, "wenkai")
        latency.append(time.perf_counter() - started)
        if raw != raws["wenkai"]:
            raise AssertionError("Repeated fixed-seed requests changed their output")
    return {"health": health, "styles": styles, "unknown_style_status": invalid.status_code,
            "request_style_order": list(order), "same_input_same_seed_reproduced": True,
            "all_style_outputs_distinct": True,
            "output_sha256": {style: hashlib.sha256(raw).hexdigest() for style, raw in raws.items()},
            "edited_skeleton_output_l1": float(difference.mean()),
            "edited_skeleton_changed_pixels": int(np.count_nonzero(difference)),
            "http_latency_seconds": {"style": "wenkai", "p50": float(np.percentile(latency, 50)),
                "p95": float(np.percentile(latency, 95)), "requests": 10, "samples": latency,
                "scope": "warm local HTTP, preprocessing, Euler32, PNG encoding and client decode"}}


def browser_audit(url, output, styles, expected_hash):
    from playwright.sync_api import sync_playwright

    started, errors, downloads, screenshots = time.monotonic(), [], [], []
    with sync_playwright() as playwright:
        environment = os.environ.copy()
        libraries = REPO / ".browser-libs/usr/lib/x86_64-linux-gnu"
        if libraries.is_dir():
            environment["LD_LIBRARY_PATH"] = str(libraries) + ":" + environment.get("LD_LIBRARY_PATH", "")
        browser = playwright.chromium.launch(headless=True, args=["--disable-gpu"], env=environment)
        page = browser.new_page(viewport={"width": 1920, "height": 1200}, accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            health = page.request.get(url + "/api/health")
            if not health.ok or health.json()["checkpoint_sha256"] != expected_hash:
                raise AssertionError("Browser connected to a different checkpoint")
            page.goto(url + "/calligen", wait_until="networkidle")
            for style in styles:
                page.get_by_role("button", name=style["name"], exact=True).wait_for()
            page.evaluate("() => document.fonts.ready")
            generate_button = page.get_by_role("button", name=re.compile("Generate Fonts"))
            if not generate_button.is_disabled():
                raise AssertionError("Blank drawing enabled generation")
            page.get_by_role("button", name="永", exact=True).click()
            page.wait_for_function("() => ![...document.querySelectorAll('button')].find(b => b.textContent.includes('Generate Fonts')).disabled")

            def generate_and_download(style, prefix):
                page.get_by_role("button", name=style["name"], exact=True).click()
                with page.expect_response(lambda response: response.url.endswith("/api/generate-font"),
                                          timeout=90000) as pending:
                    generate_button.click()
                response = pending.value
                if not response.ok:
                    raise AssertionError(response.text())
                payload = response.json()
                _, raw = read_generated(payload, style["id"])
                preview = page.get_by_alt_text("Generated Calligraphy", exact=True)
                preview.wait_for()
                if preview.get_attribute("src") != payload["generatedImageUrl"]:
                    raise AssertionError("Browser preview differs from the actual API result")
                if preview.get_attribute("data-style") != style["id"]:
                    raise AssertionError("Browser result font does not match its request")
                page.get_by_text("生成字体：" + style["name"], exact=True).wait_for()
                screenshot = output / f"{prefix}_{style['id']}.png"
                page.screenshot(path=str(screenshot), full_page=True)
                screenshots.append({"path": str(screenshot), "sha256": sha256(screenshot)})
                # A later selection must not rename the already generated result.
                alternative = next(item for item in styles if item["id"] != style["id"])
                page.get_by_role("button", name=alternative["name"], exact=True).click()
                with page.expect_download() as pending_download:
                    page.get_by_role("button", name=re.compile("Download")).click()
                download = pending_download.value
                if not download.suggested_filename.startswith(f"calligraphy-{style['id']}-"):
                    raise AssertionError("Download filename follows a later selection instead of the result")
                destination = output / f"{prefix}_{style['id']}_download.png"
                download.save_as(destination)
                if download.failure() is not None or destination.read_bytes() != raw:
                    raise AssertionError("Downloaded PNG differs from the generated image")
                downloads.append({"style": style["id"], "case": prefix,
                    "suggested_filename": download.suggested_filename,
                    "path": str(destination), "sha256": sha256(destination)})

            for style in styles:
                generate_and_download(style, "example_yong")
            page.get_by_role("button", name=re.compile("Clear Draft")).click()
            if not generate_button.is_disabled():
                raise AssertionError("Cleared canvas still enables generation")
            canvas = page.locator("canvas").first
            canvas.scroll_into_view_if_needed()
            box = canvas.bounding_box()
            if not box:
                raise AssertionError("Drawing canvas is not visible")
            for start, end in (((.44, .20), (.44, .78)), ((.20, .49), (.70, .49))):
                page.mouse.move(box["x"] + box["width"] * start[0], box["y"] + box["height"] * start[1])
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * end[0], box["y"] + box["height"] * end[1], steps=20)
                page.mouse.up()
            if not generate_button.is_enabled():
                raise AssertionError("Actual mouse drawing did not enable generation")
            generate_and_download(styles[0], "mouse_drawing")
            if errors:
                raise AssertionError(f"Browser page errors: {errors}")
            return {"checkpoint_sha256": expected_hash, "generated_styles": [s["id"] for s in styles],
                    "drawing_generated": True, "result_style_preserved_after_selection": True,
                    "downloads": downloads, "screenshots": screenshots, "page_errors": errors,
                    "seconds": time.monotonic() - started}
        except BaseException:
            try:
                page.screenshot(path=str(output / "browser_failure.png"), full_page=True)
            except Exception:
                pass
            raise
        finally:
            browser.close()


def stop_server(server):
    if server is None:
        return True
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
    return server.poll() is not None


def audit(config, arm):
    checkpoint, expected_hash, evaluation = completed_inputs(config, arm)
    output = Path(config["log_dir"]) / arm / "demo"
    output.mkdir(parents=True, exist_ok=True)
    runtime_path = output / "server_runtime.json"
    report_path = output.parent / "demo_audit.json"
    report = {"arm": arm, "started_at": now(), "status": "running", "passed": False,
              "checkpoint": str(checkpoint), "checkpoint_sha256": expected_hash,
              "visual_review_pending": True, "quality_retention_pass": evaluation["retention_pass"],
              "temporary_server_stopped_on_exit": False}
    save_json(report_path, report)
    server = server_log = reserved = None
    previous_handlers = {}

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Audit interrupted by signal {signum}")

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, interrupted)
        report["frontend"] = build_frontend(output)
        raw = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True)
        memory, utilization = [int(part.strip()) for part in raw.split(",")]
        if memory > 1024 or utilization > 5:
            raise RuntimeError("Physical GPU 0 is occupied; the audit did not stop any process")
        reserved = socket.socket()
        reserved.bind(("127.0.0.1", PORT))  # An occupied port fails before any process is created.
        reserved.listen(socket.SOMAXCONN)
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           CALLIGEN_DEVICE="cuda:0", CALLIGEN_CHECKPOINT=str(checkpoint),
                           CALLIGEN_ROOT="/data/CalliGen_czy", PYTHONUNBUFFERED="1")
        server_log = (output / "server.log").open("w")
        server = subprocess.Popen([str(REPO / ".venv/bin/python"), str(Path(__file__).resolve()),
            "--serve-child-checkpoint", str(checkpoint), "--runtime-report", str(runtime_path),
            "--socket-fd", str(reserved.fileno())], cwd=REPO, env=environment,
            pass_fds=(reserved.fileno(),), stdin=subprocess.DEVNULL, stdout=server_log,
            stderr=subprocess.STDOUT, start_new_session=True)
        reserved.close()
        reserved = None
        report["server_pid"] = server.pid
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Owned audit server exited; inspect demo/server.log")
            try:
                if requests.get(URL + "/api/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(.5)
        else:
            raise TimeoutError("Owned audit server startup timed out")
        verify_served_frontend(URL, report["frontend"])
        report["api"] = api_audit(URL, output, expected_hash, config["sampling"])
        report["browser"] = browser_audit(URL, output, report["api"]["styles"], expected_hash)
        final_health = requests.get(URL + "/api/health", timeout=10)
        final_health.raise_for_status()
        if final_health.json()["checkpoint_sha256"] != expected_hash or sha256(checkpoint) != expected_hash:
            raise AssertionError("Checkpoint changed during browser/API audit")
        stop_server(server)
        runtime = json.loads(runtime_path.read_text())
        if (runtime.get("pid") != server.pid or runtime.get("model_runner_instances") != 1
                or runtime.get("checkpoint_loads") != [str(checkpoint.resolve())]
                or runtime.get("denied_checkpoint_loads")
                or runtime.get("checkpoint_sha256") != expected_hash
                or runtime.get("num_class_embeds") != 3
                or not runtime.get("model_parameters_frozen")
                or not runtime.get("server_shutdown_completed")):
            raise AssertionError("Runtime evidence did not confirm a single student-only service")
        report["runtime"] = runtime
        report["teacher_checkpoint_loads"] = 0
        report["status"], report["passed"] = "complete", True
    except BaseException as error:
        report.update(status="failed", error=str(error), exception=type(error).__name__)
        raise
    finally:
        try:
            report["temporary_server_stopped_on_exit"] = stop_server(server)
            if server is not None:
                report["server_exit_code"] = server.returncode
            if reserved is not None:
                reserved.close()
            if server_log is not None:
                server_log.close()
            report["finished_at"] = now()
            save_json(report_path, report)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    print(json.dumps({"report": str(report_path), "passed": report["passed"],
                      "visual_review_pending": True}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="mopd")
    parser.add_argument("--serve-child-checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--runtime-report", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--socket-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve_child_checkpoint is not None:
        if args.runtime_report is None or args.socket_fd is None:
            parser.error("Internal server mode requires a runtime report and inherited socket")
        serve_child(args.serve_child_checkpoint, args.runtime_report, args.socket_fd)
    else:
        audit(load_config(args.config), args.arm)


if __name__ == "__main__":
    main()
