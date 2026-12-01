"""One process serves the trained model and the built React app on localhost."""
import base64
import binascii
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch

from calligen.imaging import white_grayscale
from calligen.inference import ModelRunner

ROOT = Path(__file__).resolve().parents[2]


class GenerateRequest(BaseModel):
    image: str = Field(max_length=12 * 1024 * 1024)
    style: str = Field(default="wenkai", max_length=80)
    mode: Literal["drawing", "template"] = "drawing"


def decode_image(data_url):
    if not data_url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
        raise ValueError("请提供 PNG、JPEG 或 WebP 图片")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        with Image.open(BytesIO(raw)) as opened:
            if min(opened.size) < 8 or max(opened.size) > 4096:
                raise ValueError("图片边长需在 8–4096 像素之间")
            image = opened.copy()
        gray = np.asarray(white_grayscale(image))
        if np.count_nonzero(gray < 128) < 8:
            raise ValueError("画布为空，请先绘制黑色笔画或载入示例")
        return image
    except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("图片数据损坏，请重新上传或绘制") from error


def create_app(checkpoint=None, device=None):
    checkpoint = checkpoint or os.environ.get("CALLIGEN_CHECKPOINT", "/data/CalliGen_czy/checkpoints/best.pt")

    @asynccontextmanager
    async def lifespan(application):
        torch.set_num_threads(4)
        application.state.runner = ModelRunner(checkpoint, device=device or os.environ.get("CALLIGEN_DEVICE"))
        application.state.lock = Lock()
        yield
        del application.state.runner

    application = FastAPI(title="CalliGen", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request, _error):
        return JSONResponse({"error": "请求格式不正确，或图片超过大小限制"}, status_code=422)

    @application.middleware("http")
    async def limit_body(request: Request, call_next):
        if request.url.path == "/api/generate-font":
            length = request.headers.get("content-length")
            if length and (not length.isdigit() or int(length) > 13 * 1024 * 1024):
                return JSONResponse({"error": "图片过大，请使用较小的图片"}, status_code=413)
        return await call_next(request)

    @application.get("/api/health")
    def health():
        runner = application.state.runner
        return {"status": "ok", "style": runner.style["id"], "step": runner.step,
                "styles": [style["id"] for style in runner.styles], "default_style": runner.default_style,
                "metric": runner.metric, "device": str(runner.device),
                "checkpoint_sha256": runner.sha256,
                "model_type": runner.model_type,
                "sampling": getattr(runner, "sampling", None)}

    @application.get("/api/styles")
    def styles():
        runner = application.state.runner
        return {"styles": runner.styles, "default_style": runner.default_style}

    @application.get("/api/font")
    def font():
        root = Path(os.environ.get("CALLIGEN_ROOT", "/data/CalliGen_czy"))
        return FileResponse(root / "fonts/LXGWWenKai-Regular.ttf", media_type="font/ttf")

    @application.get("/api/font-license")
    def font_license():
        root = Path(os.environ.get("CALLIGEN_ROOT", "/data/CalliGen_czy"))
        return FileResponse(root / "fonts/OFL.txt", media_type="text/plain")

    @application.get("/api/examples/{name}")
    def example(name: str):
        if name not in {"永", "水", "书法"}:
            return JSONResponse({"error": "示例不存在"}, status_code=404)
        return FileResponse(ROOT / "inference_skeleton" / f"{name}.jpg")

    @application.post("/api/generate-font")
    def generate(payload: GenerateRequest):
        runner = application.state.runner
        try:
            style = runner.resolve_style(payload.style)
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        try:
            image = decode_image(payload.image)
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        try:
            with application.state.lock:
                output = runner.generate(image, style=style)
            buffer = BytesIO()
            output.save(buffer, format="PNG")
            return {"generatedImageUrl": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                    "style": style}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return JSONResponse({"error": "模型暂时显存不足，请稍后重试"}, status_code=503)

    build = ROOT / "web/frontend/dist"
    if (build / "assets").is_dir():
        application.mount("/assets", StaticFiles(directory=build / "assets"), name="assets")
    application.mount("/images", StaticFiles(directory=ROOT / "web/frontend/public/images"), name="images")
    application.mount("/calligraphy", StaticFiles(directory=ROOT / "web/frontend/public/calligraphy"), name="calligraphy")

    @application.get("/{path:path}")
    def frontend(path: str):
        if path.startswith("api/"):
            return JSONResponse({"error": "接口不存在"}, status_code=404)
        index = build / "index.html"
        if not index.is_file():
            return JSONResponse({"error": "请先在 web/frontend 执行 npm run build"}, status_code=503)
        return FileResponse(index)

    return application


app = create_app()
