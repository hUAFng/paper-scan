"""Single-worker, request-scoped Studio service. No public file store."""

import asyncio
import base64
import io
import tempfile
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageOps

from experiments.fusion.m8_web import web_backend as backend
from experiments.fusion.m8_web.examples import examples
from experiments.fusion.m9_deployment.studio import evaluation, prepare

LIMIT = 10_000_000
GATE = Lock()
ROOT = Path(__file__).parent


class Invalid(ValueError):
    pass


def normalize(data):
    if not 0 < len(data) <= LIMIT:
        raise Invalid("单张需为 1 字节至 10 MB。")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            w, h = src.size
            if (
                min(w, h) < 64
                or max(w, h) > 10000
                or w * h > 20_000_000
                or getattr(src, "n_frames", 1) != 1
            ):
                raise Invalid(
                    "仅限单帧图片，短边至少 64，长边最多 10000，总像素最多 2000 万。"
                )
            src.verify()
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            src.thumbnail((1200, 1200))
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            return cv2.imencode(".png", np.asarray(rgb)[:, :, ::-1])[1].tobytes()
    except Invalid:
        raise
    except Exception as exc:
        raise Invalid("图片损坏或格式不支持，请选择 JPG、PNG 或 WebP。") from exc


def png(a, thumb=False):
    if thumb and max(a.shape[:2]) > 480:
        k = 480 / max(a.shape[:2])
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    return (
        "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1]).decode()
    )


def execute(body, sizes, options):
    t = time.perf_counter()
    cpu = time.process_time()
    inputs = []
    pos = 0
    for i, n in enumerate(sizes):
        try:
            inputs.append(normalize(body[pos : pos + n]))
        except Invalid as exc:
            raise Invalid(f"第 {i + 1} 张：{exc}") from exc
        pos += n
    if not sizes:
        inputs = examples(options["mode"])
    old = backend.UPLOAD_ROOT, backend.OUTPUT_ROOT
    with tempfile.TemporaryDirectory(prefix="paper91-") as folder:
        try:
            backend.UPLOAD_ROOT = Path(folder) / "in"
            backend.OUTPUT_ROOT = Path(folder) / "out"
            r = backend.run_task(inputs, **options, ocr="不执行")
        finally:
            backend.UPLOAD_ROOT, backend.OUTPUT_ROOT = old
    data = {k: r[k] for k in ("ok", "status", "message")}
    if r["ok"]:
        data.update(
            original=png(r["original_gallery"][0][0]),
            raw=png(r["raw"]),
            enhanced=png(r["enhanced"]),
            overlay=png(r["overlay"]),
            accepted=r["frame_indices"],
            rejected=r["rejected"],
        )
        more = []
        for key, label in (
            ("fusion_preview", "融合中间图"),
            ("grid", "水平反向坐标"),
            ("valid", "几何有效"),
            ("unreliable", "不可靠"),
            ("uncertain", "不确定"),
        ):
            if r.get(key) is not None:
                more.append([label, png(r[key], True)])
        for key in ("aligned_gallery", "weight_gallery", "quality_gallery"):
            more.extend([[label, png(img, True)] for img, label in r[key]])
        data["more"] = more
    elif r.get("partial") is not None:
        data["partial"] = png(r["partial"])
    data.update(
        seconds=round(time.perf_counter() - t, 3),
        cpu=round(time.process_time() - cpu, 3),
    )
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


def create(ready, notice):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def index():
        import markdown_it
        from markupsafe import escape

        page = (ROOT / "index.html").read_text(encoding="utf8")
        return HTMLResponse(
            page.replace("@NOTICE@", str(escape(notice))).replace(
                "@EVAL@",
                markdown_it.MarkdownIt("commonmark", {"html": False})
                .enable("table")
                .render(evaluation()),
            )
        )

    @app.post("/restore")
    async def restore(
        request: Request, source: str, mode: str, fusion: str, dewarp: str, order: str
    ):
        if not GATE.acquire(False):
            return JSONResponse(
                {"status": "BUSY", "message": "正在处理其他任务，请稍后重试。"}, 429
            )
        try:
            if (
                source not in ("demo", "upload")
                or mode not in ("fusion", "joint", "dewarp")
                or fusion not in ("weighted", "average", "median")
                or dewarp not in ("traditional", "model")
                or order not in ("AB", "BA")
            ):
                raise Invalid("请选择有效的任务和参数。")
            raw = request.headers.get("x-frame-sizes", "")
            if (
                len(raw) > 50
                or request.headers.get("content-type") != "application/octet-stream"
            ):
                raise Invalid("文件信息无效。")
            sizes = (
                [int(n) if n.isdecimal() else 0 for n in raw.split(",")] if raw else []
            )
            if source == "upload" and (
                len(sizes) != 1 if mode == "dewarp" else not 2 <= len(sizes) <= 5
            ):
                raise Invalid("展平需 1 张，融合与联合需 2–5 张。")
            if (source == "demo" and sizes) or any(not 0 < n <= LIMIT for n in sizes):
                raise Invalid("每张图片须非空且不超过 10 MB。")
            if request.headers.get("content-length", str(sum(sizes))) != str(
                sum(sizes)
            ):
                raise Invalid("文件长度不符。")
            if mode != "fusion" and dewarp == "model" and not ready:
                return JSONResponse(
                    {
                        "status": "DEPENDENCY_MISSING",
                        "message": "UVDoc 未就绪，请使用传统展平。",
                    },
                    503,
                )
            body = bytearray()
            async with asyncio.timeout(90):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > sum(sizes):
                        raise Invalid("文件过大。")
                    body.extend(chunk)
            if len(body) != sum(sizes):
                raise Invalid("文件不完整。")
            import anyio

            return await anyio.to_thread.run_sync(
                execute,
                body,
                sizes,
                {"mode": mode, "fusion": fusion, "dewarp": dewarp, "order": order},
            )
        except (Invalid, TimeoutError) as exc:
            return JSONResponse(
                {"status": "INVALID_UPLOAD", "message": str(exc) or "上传超时。"}, 400
            )
        except Exception:  # noqa: BLE001 - public boundary must not expose paths
            return JSONResponse(
                {
                    "status": "PROCESSING_FAILED",
                    "message": "处理失败，请检查图片后重试。",
                },
                500,
            )
        finally:
            GATE.release()

    return app


def main(local=False):
    import uvicorn

    cv2.setNumThreads(1)
    ready, notice = prepare()
    print(notice, flush=True)
    uvicorn.run(
        create(ready, notice),
        host="127.0.0.1" if local else "0.0.0.0",
        port=7891 if local else 7860,
        access_log=False,
        limit_concurrency=12,
    )


if __name__ == "__main__":
    main(local=True)
