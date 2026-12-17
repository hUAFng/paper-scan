"""Validated, session-scoped adapter from Gradio uploads to core pipelines."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.joint import Options, recover

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 80 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_OUTPUT_SIDE = 2400
MAX_OUTPUT_PIXELS = 4_000_000
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "paper_scan_m8_uploads"
OUTPUT_ROOT = Path(tempfile.gettempdir()) / "paper_scan_m8_results"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
_OCR_ENGINE = None


def _as_paths(files):
    if files is None:
        return []
    if isinstance(files, (str, Path)):
        return [Path(files)]
    return [Path(item if isinstance(item, (str, Path)) else item.name) for item in files]


def validate_and_copy(files, *, multiple: bool) -> tuple[list[Path], tempfile.TemporaryDirectory]:
    paths = _as_paths(files)
    if not paths:
        raise ValueError("请先上传图片。")
    if len(paths) > (8 if multiple else 1) or (multiple and len(paths) < 2):
        raise ValueError("单帧模式需要1张，多帧模式需要2至8张图片。")
    total = sum(p.stat().st_size for p in paths)
    if total > MAX_TOTAL_BYTES:
        raise ValueError("本次上传总量超过80 MiB。")
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    temp = tempfile.TemporaryDirectory(prefix="task-", dir=UPLOAD_ROOT)
    safe_paths = []
    try:
        for i, source in enumerate(paths):
            if source.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"第{i + 1}张图片超过15 MiB。")
            with Image.open(source) as im:
                if im.format not in ALLOWED_FORMATS:
                    raise ValueError(f"第{i + 1}个文件不是支持的图片格式。")
                w, h = im.size
                if w < 2 or h < 2 or w * h > MAX_PIXELS:
                    raise ValueError(f"第{i + 1}张图片尺寸无效或超过2000万像素。")
                im.verify()
            dest = Path(temp.name) / f"frame-{i + 1}.image"
            shutil.copyfile(source, dest)
            safe_paths.append(dest)
        return safe_paths, temp
    except Exception:
        temp.cleanup()
        raise


def _clean(value):
    if isinstance(value, dict):
        return {
            str(k): _clean(v)
            for k, v in value.items()
            if not any(token in str(k).lower() for token in ("path", "filename", "filepath", "input"))
        }
    if isinstance(value, (list, tuple)):
        return [_clean(x) for x in value]
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "omitted": True}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return "[omitted]"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _png_path(array: np.ndarray, stem: str) -> str:
    task = Path(tempfile.gettempdir()) / "paper_scan_m8_results" / uuid.uuid4().hex
    task.mkdir(parents=True)
    target = task / f"{stem}.png"
    ok, encoded = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError("PNG编码失败。")
    encoded.tofile(str(target))
    return str(target)


def cleanup_expired_outputs(max_age_seconds: int = 3600) -> int:
    root = Path(tempfile.gettempdir()) / "paper_scan_m8_results"
    if not root.exists():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    for child in root.iterdir():
        try:
            if child.stat().st_mtime < cutoff:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


def _mask(mask):
    return (mask.astype(np.uint8) * 255) if mask is not None else None


def _grid_preview(grid):
    if grid is None:
        return None
    x = cv2.normalize(grid[..., 0], None, 0, 179, cv2.NORM_MINMAX).astype(np.uint8)
    y = cv2.normalize(grid[..., 1], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsv = np.dstack((x, np.full_like(x, 220), y))
    return cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB)


def run_task(files, *, mode, fusion="weighted", dewarp="traditional", order="BA",
             reference=1, long_side=1200, shrink=1.0, width=0, height=0,
             rotate180=False, display="原色恢复", ocr="不执行"):
    """Run a bounded operation. Returns a UI-ready result dict without private paths."""
    started = time.perf_counter()
    multiple = mode in {"fusion", "joint"}
    try:
        safe_paths, temp = validate_and_copy(files, multiple=multiple)
    except (ValueError, OSError) as exc:
        return {"ok": False, "status": "INVALID_UPLOAD", "message": str(exc),
                "elapsed_ms": (time.perf_counter() - started) * 1000}
    try:
        if not 2 <= int(long_side) <= 2400:
            raise ValueError("工作长边必须在 2 到 2400 像素之间。")
        if not 1 <= int(reference) <= len(safe_paths):
            raise ValueError("参考帧编号超出上传范围。")
        output_size = None
        if int(width) or int(height):
            if not (int(width) >= 2 and int(height) >= 2):
                raise ValueError("输出宽高需要同时填写且至少为2。")
            if max(int(width), int(height)) > MAX_OUTPUT_SIDE or int(width) * int(height) > MAX_OUTPUT_PIXELS:
                raise ValueError("输出尺寸超过2400边长或400万像素上限。")
            output_size = (int(width), int(height))
        if mode == "legacy" and len(safe_paths) != 1:
            raise ValueError("普通扫描只接受一张图片。")
        if mode == "legacy":
            from app import scan_one
            image, info = scan_one(safe_paths[0])
            if image is None:
                return {"ok": False, "status": "SCAN_FAILED", "message": info.get("error_detail", "扫描失败"), "elapsed_ms": (time.perf_counter()-started)*1000}
            raw = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
            result = None
            enhanced = raw
        else:
            actual_mode = {"standard": "standard", "dewarp": "dewarp", "fusion": "fusion", "joint": "joint"}[mode]
            result = recover(safe_paths, Options(
                mode=actual_mode, order=order, fusion=fusion, dewarp=dewarp,
                reference_index=int(reference)-1, long_side=int(long_side), shrink=float(shrink),
                output_size=output_size, rotate180=bool(rotate180)))
            if not result.success:
                partial_image = None
                if result.partial and result.fusion is not None and result.fusion.success and result.fusion.image is not None:
                    partial_image = _rgb(result.fusion.image)
                return {"ok": False, "status": result.status, "message": result.message,
                        "partial": partial_image, "elapsed_ms": result.times.get("total_ms", (time.perf_counter()-started)*1000),
                        "diagnostics": _clean(result.diagnostics)}
            raw, enhanced = result.raw, result.image
        selected = enhanced if display == "增强结果" else raw
        valid = result.valid_mask if result is not None else None
        unreliable = result.unreliable_mask if result is not None else None
        uncertain = result.uncertain_mask if result is not None else None
        fusion_result = result.fusion if result is not None else None
        dewarp_result = result.dewarps.get(int(reference) - 1) if result is not None else None
        weights = []
        if fusion_result and fusion_result.weight_maps:
            for i, wm in enumerate(fusion_result.weight_maps[:8]):
                normalized = np.nan_to_num(wm, nan=0.0, posinf=0.0, neginf=0.0)
                if normalized.ndim == 3:
                    normalized = normalized.max(axis=2)
                normalized = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                weights.append(cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO))
        ocr_text = ""
        ocr_notice = "未请求OCR"
        if ocr != "不执行":
            try:
                global _OCR_ENGINE
                from rapidocr import RapidOCR
                if _OCR_ENGINE is None:
                    _OCR_ENGINE = RapidOCR()
                source_for_ocr = raw if ocr == "识别原色结果" else enhanced
                ocr_result = _OCR_ENGINE(source_for_ocr)
                texts = list(ocr_result.txts or [])
                ocr_text = "\n".join(str(text) for text in texts)
                ocr_notice = f"RapidOCR 已运行，识别 {len(texts)} 项，耗时 {float(ocr_result.elapse):.3f}s"
            except ModuleNotFoundError:
                ocr_notice = "RapidOCR 未安装，本次未运行"
            except (RuntimeError, ValueError, OSError, TypeError, ImportError) as exc:
                ocr_notice = f"OCR 失败：{type(exc).__name__}"
        diagnostics = {
            "status": result.status if result is not None else "OK",
            "message": result.message if result is not None else "legacy grayscale scan",
            "frame_indices_1_based": [i + 1 for i in result.frame_indices] if result is not None else [1],
            "rejected_1_based": {str(i + 1): reason for i, reason in result.rejected.items()} if result is not None else {},
            "times_ms": _clean(result.times) if result is not None else {},
            "diagnostics": _clean(result.diagnostics) if result is not None else {},
            "masks": {
                "valid_pixels": int(valid.sum()) if valid is not None else None,
                "unreliable_pixels": int(unreliable.sum()) if unreliable is not None else None,
                "uncertain_pixels": int(uncertain.sum()) if uncertain is not None else None,
                "uncertain_available": uncertain is not None,
            },
            "elapsed_wall_ms": (time.perf_counter() - started) * 1000,
            "ocr": ocr_notice,
        }
        # All download artifacts are isolated under a random per-task directory and expire after one hour.
        downloads = {}
        cleanup_expired_outputs()
        for name, data in (("raw", raw), ("enhanced", enhanced), ("valid_mask", _mask(valid)),
                           ("unreliable_mask", _mask(unreliable)), ("uncertain_mask", _mask(uncertain))):
            if data is not None:
                downloads[name] = _png_path(data, name)
        json_file = Path(OUTPUT_ROOT) / uuid.uuid4().hex / "diagnostics.json"
        json_file.parent.mkdir()
        json_file.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        downloads["diagnostics"] = str(json_file)
        if ocr_text:
            txt = json_file.parent / "ocr.txt"
            txt.write_text(ocr_text, encoding="utf-8")
            downloads["ocr"] = str(txt)
        return {
            "ok": True, "status": diagnostics["status"], "message": diagnostics["message"],
            "raw": _rgb(raw), "enhanced": _rgb(enhanced), "selected": _rgb(selected),
            "grid": _grid_preview(dewarp_result.grid) if dewarp_result is not None else None,
            "valid": _mask(valid), "unreliable": _mask(unreliable), "uncertain": _mask(uncertain),
            "weights": [_rgb(w) for w in weights], "fusion_preview": _rgb(fusion_result.image) if fusion_result and fusion_result.image is not None else None,
            "frame_indices": diagnostics["frame_indices_1_based"], "rejected": diagnostics["rejected_1_based"],
            "diagnostics": diagnostics, "downloads": downloads,
            "ocr_text": ocr_text,
        }
    finally:
        temp.cleanup()
