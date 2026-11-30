"""Exercise the running real-model demo, including drawing and PNG download."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--root", type=Path, default=Path("/data/CalliGen_czy"))
    args = parser.parse_args()
    outputs = args.root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    started, errors, generated = time.monotonic(), [], []
    with sync_playwright() as playwright:
        environment = os.environ.copy()
        libraries = Path(__file__).resolve().parents[1] / ".browser-libs/usr/lib/x86_64-linux-gnu"
        if libraries.is_dir():
            environment["LD_LIBRARY_PATH"] = str(libraries) + ":" + environment.get("LD_LIBRARY_PATH", "")
        browser = playwright.chromium.launch(headless=True, args=["--disable-gpu"], env=environment)
        page = browser.new_page(viewport={"width": 1920, "height": 1200})
        page.on("pageerror", lambda error: errors.append(str(error)))
        health = page.request.get(args.url + "/api/health")
        assert health.ok, health.text()
        page.goto(args.url + "/calligen", wait_until="networkidle")
        page.get_by_role("button", name="霞鹜文楷", exact=True).wait_for()
        page.evaluate("() => document.fonts.ready")
        generate = page.get_by_role("button", name=re.compile("Generate Fonts"))
        assert generate.is_disabled(), "Blank drawing enabled generation"
        for name in ("永", "水", "书法"):
            page.get_by_role("button", name=name, exact=True).click()
            page.wait_for_function("() => ![...document.querySelectorAll('button')].find(b => b.textContent.includes('Generate Fonts')).disabled")
            with page.expect_response(lambda response: response.url.endswith("/api/generate-font"), timeout=90000) as response_info:
                generate.click()
            response = response_info.value
            assert response.ok, response.text()
            payload = response.json()
            image = page.get_by_alt_text("Generated Calligraphy")
            image.wait_for()
            assert image.get_attribute("src") == payload["generatedImageUrl"]
            raw = base64.b64decode(payload["generatedImageUrl"].split(",", 1)[1])
            result = Image.open(BytesIO(raw)).convert("L")
            assert result.size == (512, 512)
            assert np.count_nonzero(np.asarray(result) < 128) > 100
            generated.append(name)
        with page.expect_download() as download_info:
            page.get_by_role("button", name=re.compile("Download")).click()
        download = download_info.value
        download.save_as(outputs / "browser_download.png")
        assert download.failure() is None
        assert Image.open(outputs / "browser_download.png").size == (512, 512)
        page.screenshot(path=str(outputs / "demo.png"), full_page=True)
        page.get_by_role("button", name=re.compile("Clear Draft")).click()
        assert generate.is_disabled()
        canvas = page.locator("canvas").first
        box = canvas.bounding_box()
        assert box
        page.mouse.move(box["x"] + 220, box["y"] + 100)
        page.mouse.down()
        page.mouse.move(box["x"] + 220, box["y"] + 400, steps=20)
        page.mouse.up()
        page.mouse.move(box["x"] + 100, box["y"] + 250)
        page.mouse.down()
        page.mouse.move(box["x"] + 350, box["y"] + 250, steps=20)
        page.mouse.up()
        assert generate.is_enabled()
        with page.expect_response(lambda response: response.url.endswith("/api/generate-font"), timeout=90000) as drawn_response:
            generate.click()
        assert drawn_response.value.ok, drawn_response.value.text()
        assert not errors, errors
        summary = {"health": health.json(), "examples_generated": generated,
                   "drawing_generated": True, "download_verified": True,
                   "page_errors": errors, "seconds": round(time.monotonic() - started, 2)}
        browser.close()
    (args.root / "logs/browser_check.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
