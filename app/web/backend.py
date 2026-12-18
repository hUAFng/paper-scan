"""Validated adapter from Gradio's binary uploads to the Paper-Scan pipelines."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
import uuid
import warnings
from numbers import Integral, Real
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
MAX_FRAMES = 8
MAX_LONG_SIDE = 1200
ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}
MODES = {"legacy", "standard", "dewarp", "fusion", "joint"}
FUSION_METHODS = {"average", "median", "weighted"}
DEWARP_METHODS = {"traditional", "model"}
ORDERS = {"BA", "AB"}
DISPLAYS = {"原色恢复", "增强结果"}
OCR_MODES = {"不执行", "识别原色结果", "识别增强结果"}
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "paper_scan_m81_uploads"
OUTPUT_ROOT = Path(tempfile.gettempdir()) / "paper_scan_m81_results"
_OCR_ENGINE = None


def _as_uploads(files) -> list[bytes]:
    """Accept only Gradio binary payloads, never client-supplied server paths."""
    if files is None:
        return []
    if isinstance(files, bytes):
        return [files]
    if isinstance(files, list) and all(isinstance(item, bytes) for item in files):
        return files
    raise ValueError("上传数据无效。请通过网页图片上传控件重新选择。")


def _is_int(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    number = float(value)
    return math.isfinite(number) and number.is_integer()


def _is_number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_options(*, mode, fusion, dewarp, order, reference, long_side, shrink,
                     width, height, rotate180, display, ocr, file_count):
    """Validate every callback/API value without coercing invalid values."""
    if mode not in MODES:
        return "模式参数无效。"
    if fusion not in FUSION_METHODS:
        return "融合方法参数无效。"
    if dewarp not in DEWARP_METHODS:
        return "展平方法参数无效。"
    if order not in ORDERS:
        return "处理顺序必须是 BA 或 AB。"
    if display not in DISPLAYS:
        return "结果显示模式无效。"
    if ocr not in OCR_MODES:
        return "OCR 选项无效。"
    if not isinstance(rotate180, bool):
        return "旋转选项必须为布尔值。"
    multi = mode in {"fusion", "joint"}
    if not _is_int(file_count) or file_count < (2 if multi else 1) or file_count > (MAX_FRAMES if multi else 1):
        return "单帧模式需1张，多帧模式需2至8张图片。"
    if not _is_int(reference) or not 1 <= reference <= file_count:
        return "参考帧编号无效。"
    if not _is_int(long_side) or not 120 <= long_side <= MAX_LONG_SIDE:
        return "工作长边需为120至1200之间的整数。"
    if not _is_number(shrink) or not 0.5 <= float(shrink) <= 1.5:
        return "shrink 必须是0.5至1.5之间的有限数。"
    if dewarp != "model" and float(shrink) != 1.0:
        return "只有 UVDoc 模型模式可使用非1.0的 shrink。"
    if not _is_int(width) or not _is_int(height):
        return "输出宽度和高度必须为整数。"
    if width < 0 or height < 0:
        return "输出尺寸不能为负数。"
    if max(width, height) > MAX_OUTPUT_SIDE:
        return "输出尺寸超过上限（边长2400、总像素400万）。"
    if (width == 0) != (height == 0):
        return "输出宽度和高度必须同时填写，或同时设为0自动确定。"
    if width and (width < 2 or height < 2 or max(width, height) > MAX_OUTPUT_SIDE or width * height > MAX_OUTPUT_PIXELS):
        return "输出尺寸超过上限（边长2400、总像素400万）。"
    if width and mode not in {"dewarp", "joint"}:
        return "仅曲面展平和联合恢复支持指定输出尺寸。"
    if mode == "legacy" and (dewarp != "traditional" or float(shrink) != 1.0 or width or height):
        return "原有灰度扫描不接受展平或输出尺寸参数。"
    return None


def validate_and_copy(files, *, multiple: bool) -> tuple[list[Path], tempfile.TemporaryDirectory]:
    uploads = _as_uploads(files)
    if not uploads:
        raise ValueError("请先上传图片。")
    if len(uploads) > (MAX_FRAMES if multiple else 1) or (multiple and len(uploads) < 2):
        raise ValueError("单帧模式需要1张，多帧模式需要2至8张图片。")
    if any(not payload or len(payload) > MAX_FILE_BYTES for payload in uploads):
        raise ValueError("图片为空或单文件超过15 MiB。")
    if sum(map(len, uploads)) > MAX_TOTAL_BYTES:
        raise ValueError("本次上传总量超过80 MiB。")

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    temp = tempfile.TemporaryDirectory(prefix="task-", dir=UPLOAD_ROOT)
    safe_paths: list[Path] = []
    try:
        for i, payload in enumerate(uploads):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(__import__("io").BytesIO(payload)) as im:
                        if im.format not in ALLOWED_FORMATS:
                            raise ValueError(f"第{i + 1}个文件不是支持的图片格式。")
                        width, height = im.size
                        if width < 2 or height < 2 or width * height > MAX_PIXELS:
                            raise ValueError(f"第{i + 1}张图片尺寸无效或超过2000万像素。")
                        if getattr(im, "n_frames", 1) != 1:
                            raise ValueError(f"第{i + 1}个文件包含多页或动画帧，当前仅接受单帧图片。")
                        im.verify()
            except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                raise ValueError(f"第{i + 1}张图片损坏或无法安全解码。") from exc
            suffix = ALLOWED_FORMATS[im.format]
            path = Path(temp.name) / f"frame-{i + 1}{suffix}"
            path.write_bytes(payload)
            safe_paths.append(path)
        return safe_paths, temp
    except Exception:
        temp.cleanup()
        raise


def _clean(value):
    if isinstance(value, str):
        return _error("", value)["message"]
    if isinstance(value, dict):
        return {
            str(k): _clean(v)
            for k, v in value.items()
            if not any(token in str(k).lower() for token in ("path", "filename", "filepath", "input"))
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "omitted": True}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return "[omitted]"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def cleanup_expired_outputs(max_age_seconds: int = 3600) -> int:
    """Remove expired task folders, retaining recently modified/downloaded files."""
    removed = 0
    cutoff = time.time() - max_age_seconds
    for root in (UPLOAD_ROOT, OUTPUT_ROOT):
        if not root.exists():
            continue
        for child in root.iterdir():
            try:
                if child.is_symlink():
                    child.unlink()
                    removed += 1
                elif child.stat().st_mtime < cutoff:
                    shutil.rmtree(child) if child.is_dir() else child.unlink()
                    removed += 1
            except OSError:
                continue
    return removed


def _rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


def _preview(path, caption):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    thumb = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return (_rgb(thumb), caption)


def _weight_map(weight, valid, caption):
    # Weights are normalized by the fusion algorithm. Keep a fixed 0..1 color scale.
    plane = np.asarray(weight, dtype=np.float32)
    if plane.ndim == 3:
        plane = plane.max(axis=2)
    gray = np.clip(plane, 0.0, 1.0)
    colored = cv2.applyColorMap(np.round(gray * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    if valid is not None:
        colored[~valid] = (105, 105, 105)
    return (_rgb(colored), caption)


def _quality_maps(fusion_result, source_ids):
    if fusion_result is None:
        return []
    rows = fusion_result.diagnostics.get("quality")
    if not isinstance(rows, list):
        return []
    fields = (("shadow", "阴影质量"), ("glare", "反光质量"),
              ("photometric_sharpness", "清晰度质量"), ("exposure", "曝光质量"),
              ("structure", "局部结构一致性"))
    output = []
    for local, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        original = source_ids[local] if local < len(source_ids) else local
        for key, label in fields:
            plane = row.get(key)
            if isinstance(plane, np.ndarray) and plane.ndim == 2:
                # Quality maps use their documented raw values; visualization only clips to display range.
                display = np.nan_to_num(plane, nan=0.0, posinf=1.0, neginf=0.0)
                display = np.clip(display, 0, 1)
                colored = cv2.applyColorMap(np.round(display * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                output.append((_rgb(colored), f"原始帧{original + 1} · {label}"))
    return output


def _mask_overlay(image, valid, unreliable, uncertain, *, show_invalid=True,
                  show_risk=True, show_uncertain=True, opacity=0.45):
    if image is None:
        return None
    canvas = image.copy().astype(np.float32)
    valid = np.ones(image.shape[:2], bool) if valid is None else valid
    unreliable = np.zeros(image.shape[:2], bool) if unreliable is None else unreliable
    invalid = ~valid
    if show_invalid:
        canvas[invalid] = canvas[invalid] * (1 - opacity) + np.array([110, 110, 110]) * opacity
    if show_risk:
        risk = unreliable & valid
        canvas[risk] = canvas[risk] * (1 - opacity) + np.array([220, 35, 45]) * opacity
    if show_uncertain and uncertain is not None:
        uncertain_pixels = uncertain & valid
        canvas[uncertain_pixels] = canvas[uncertain_pixels] * (1 - opacity) + np.array([245, 190, 25]) * opacity
    if valid.any():
        contours, _ = cv2.findContours(valid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (40, 220, 70), 2)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _save_artifacts(artifacts: dict[str, np.ndarray | bytes | str]) -> dict[str, str]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    task = OUTPUT_ROOT / uuid.uuid4().hex
    task.mkdir()
    saved = {}
    try:
        for key, item in artifacts.items():
            if isinstance(item, np.ndarray):
                ok, data = cv2.imencode(".png", item)
                if not ok:
                    raise RuntimeError("PNG编码失败。")
                path = task / f"{key}.png"
                path.write_bytes(data.tobytes())
            else:
                suffix = ".txt" if key == "ocr" else ".json"
                path = task / f"{key}{suffix}"
                path.write_text(item.decode("utf-8") if isinstance(item, bytes) else str(item), encoding="utf-8")
            saved[key] = str(path)
        return saved
    except Exception:
        shutil.rmtree(task, ignore_errors=True)
        raise


def _error(status, message, elapsed_ms=0.0):
    message = str(message)
    message = re.sub(r"(?i)(?:[a-z]:[\\/]|\\\\)[^\s\"']+", "[本机路径已隐藏]", message)
    message = re.sub(r"(?<![\w])/(?:home|tmp|var|opt|workspace)/[^\s\"']+", "[本机路径已隐藏]", message)
    return {"ok": False, "status": status, "message": message, "elapsed_ms": elapsed_ms}


def run_task(files, *, mode, fusion="weighted", dewarp="traditional", order="BA",
             reference=1, long_side=1200, shrink=1.0, width=0, height=0,
             rotate180=False, display="原色恢复", ocr="不执行",
             show_invalid=True, show_risk=True, show_uncertain=True, overlay_opacity=0.45):
    """Validate API values, run a real core pipeline, and return UI-ready data."""
    started = time.perf_counter()
    try:
        uploads = _as_uploads(files)
        error = validate_options(mode=mode, fusion=fusion, dewarp=dewarp, order=order,
                                 reference=reference, long_side=long_side, shrink=shrink,
                                 width=width, height=height, rotate180=rotate180,
                                 display=display, ocr=ocr, file_count=len(uploads))
        if error:
            return _error("INVALID_INPUT", error, (time.perf_counter() - started) * 1000)
        # Gradio Number and Slider widgets may serialize whole values as floats.
        reference, long_side = int(reference), int(long_side)
        width, height = int(width), int(height)
        if not _is_number(overlay_opacity) or not 0 <= float(overlay_opacity) <= 0.8:
            return _error("INVALID_INPUT", "叠加透明度需为0至0.8之间的有限数。")
        safe_paths, temp = validate_and_copy(uploads, multiple=mode in {"fusion", "joint"})
    except (ValueError, OSError, TypeError, OverflowError, SyntaxError) as exc:
        return _error("INVALID_UPLOAD", str(exc), (time.perf_counter() - started) * 1000)

    try:
        cleanup_expired_outputs()
        originals = [_preview(path, f"输入帧{i + 1}" + (" · 参考帧" if i + 1 == reference else "")) for i, path in enumerate(safe_paths)]
        if mode == "legacy":
            from app import scan_one
            image, info = scan_one(safe_paths[0])
            if image is None:
                return _error("SCAN_FAILED", info.get("error_detail", "扫描失败"), (time.perf_counter() - started) * 1000)
            raw = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
            result = None
            enhanced = raw
        else:
            output_size = (width, height) if width else None
            result = recover(safe_paths, Options(
                mode=mode, order=order, fusion=fusion, dewarp=dewarp,
                reference_index=reference - 1, long_side=long_side,
                shrink=float(shrink), output_size=output_size, rotate180=rotate180))
            if not result.success:
                partial = None
                if result.partial and result.fusion is not None and result.fusion.success and result.fusion.image is not None:
                    partial = _rgb(result.fusion.image)
                return {**_error(result.status, result.message, result.times.get("total_ms", 0)),
                        "partial": partial, "diagnostics": _clean(result.diagnostics)}
            raw, enhanced = result.raw, result.image

        fusion_result = result.fusion if result is not None else None
        source_ids = list(range(len(safe_paths)))
        aligned_gallery = []
        weight_gallery = []
        if result is not None and fusion_result is not None:
            fusion_inputs = result.diagnostics.get("fusion_inputs", list(range(len(safe_paths))))
            if not isinstance(fusion_inputs, list):
                fusion_inputs = list(range(len(safe_paths)))
            source_ids = [fusion_inputs[i] for i in fusion_result.frame_indices if isinstance(i, Integral) and 0 <= i < len(fusion_inputs)]
            if len(source_ids) != len(fusion_result.aligned_images):
                source_ids = result.frame_indices[:len(fusion_result.aligned_images)]
            accepted = set(result.frame_indices)
            rejected = {i: _clean(reason) for i,reason in result.rejected.items()}
            originals = [(image, label + (" · 已接纳" if i in accepted else " · 已拒绝"))
                         for i, (image,label) in enumerate(originals)]
            for original_id, aligned in zip(source_ids, fusion_result.aligned_images):
                state = "已接纳" if original_id in accepted else "状态未知"
                aligned_gallery.append((_rgb(aligned), f"原始帧{original_id + 1} · {state}"))
            for local, wm in enumerate(fusion_result.weight_maps):
                original_id = source_ids[local] if local < len(source_ids) else local
                mean_weight = float(np.asarray(wm, np.float32).mean())
                weight_gallery.append(_weight_map(wm, fusion_result.valid_mask,
                                                  f"原始帧{original_id + 1} · 平均权重 {mean_weight:.3f} · 色标0–1"))
        else:
            rejected = {}
        valid = result.valid_mask if result is not None else None
        unreliable = result.unreliable_mask if result is not None else None
        uncertain = result.uncertain_mask if result is not None else None
        overlay = _mask_overlay(_rgb(raw), valid, unreliable, uncertain, show_invalid=show_invalid,
                                show_risk=show_risk, show_uncertain=show_uncertain,
                                opacity=float(overlay_opacity))
        quality_gallery = _quality_maps(fusion_result, source_ids)

        ocr_text = ""
        ocr_notice = "未请求 OCR"
        if ocr in {"识别原色结果", "识别增强结果"}:
            try:
                global _OCR_ENGINE
                from rapidocr import RapidOCR
                if _OCR_ENGINE is None:
                    _OCR_ENGINE = RapidOCR()
                ocr_result = _OCR_ENGINE(raw if ocr == "识别原色结果" else enhanced)
                ocr_text = "\n".join(str(text) for text in (ocr_result.txts or []))
                ocr_notice = f"RapidOCR 识别{len(ocr_result.txts or [])}项，用时{float(ocr_result.elapse):.3f}s"
            except ModuleNotFoundError:
                ocr_notice = "可选依赖 rapidocr 未安装，图像恢复已完成，OCR未运行。"
            except Exception as exc:  # noqa: BLE001 - optional inference backend
                ocr_notice = f"OCR失败，图像恢复结果仍可用（{type(exc).__name__}）。"

        times = result.times if result is not None else {}
        mask_stats = {
            "denominator_pixels": int(raw.shape[0] * raw.shape[1]),
            "valid_pixels": int(valid.sum()) if valid is not None else None,
            "invalid_pixels": int((~valid).sum()) if valid is not None else None,
            "unreliable_valid_pixels": int((unreliable & valid).sum()) if unreliable is not None and valid is not None else None,
            "uncertain_valid_pixels": int((uncertain & valid).sum()) if uncertain is not None and valid is not None else None,
            "uncertain_available": uncertain is not None,
        }
        if mask_stats["denominator_pixels"]:
            for key in ("valid_pixels", "invalid_pixels", "unreliable_valid_pixels", "uncertain_valid_pixels"):
                mask_stats[key.removesuffix("_pixels") + "_fraction"] = (
                    mask_stats[key] / mask_stats["denominator_pixels"] if mask_stats[key] is not None else None
                )
        registration = fusion_result.diagnostics.get("registration", []) if fusion_result else []
        diagnostics = {
            "status": result.status if result is not None else "OK",
            "message": _clean(result.message) if result is not None else "legacy grayscale scan",
            "contract_version": "1.0",
            "frame_indices_1_based": [i + 1 for i in result.frame_indices] if result is not None else [1],
            "rejected_1_based": {str(i + 1): reason for i, reason in rejected.items()},
            "registration": _clean(registration),
            "times_ms": _clean(times),
            "mask_statistics": mask_stats,
            "quality_maps_available": [caption for _, caption in quality_gallery],
            "uncertainty": "provided" if uncertain is not None else "not provided by selected method",
            "order_stages": (["原始照片", "逐帧展平", "配准", "融合", "最终恢复"] if order == "AB" else ["原始照片", "配准", "融合（曲面坐标）", "展平", "最终恢复"]) if mode == "joint" else [],
            "elapsed_wall_ms": (time.perf_counter() - started) * 1000,
            "ocr": ocr_notice,
        }
        artifacts: dict[str, np.ndarray | str] = {"raw": raw, "enhanced": enhanced}
        if valid is not None:
            artifacts["valid_mask"] = valid.astype(np.uint8) * 255
        if unreliable is not None:
            artifacts["unreliable_mask"] = unreliable.astype(np.uint8) * 255
        if uncertain is not None:
            artifacts["uncertain_mask"] = uncertain.astype(np.uint8) * 255
        if fusion_result is not None and fusion_result.image is not None:
            artifacts["fusion"] = fusion_result.image
        artifacts["diagnostics"] = json.dumps(diagnostics, ensure_ascii=False, indent=2)
        if ocr_text:
            artifacts["ocr"] = ocr_text
        downloads = _save_artifacts(artifacts)
        grid_result = result.dewarps.get(reference - 1) if result is not None else None
        return {
            "ok": True, "status": diagnostics["status"], "message": diagnostics["message"],
            "raw": _rgb(raw), "enhanced": _rgb(enhanced),
            "selected": _rgb(enhanced if display == "增强结果" else raw),
            "overlay": overlay, "valid": valid.astype(np.uint8) * 255 if valid is not None else None,
            "unreliable": unreliable.astype(np.uint8) * 255 if unreliable is not None else None,
            "uncertain": uncertain.astype(np.uint8) * 255 if uncertain is not None else None,
            "grid": _rgb(cv2.applyColorMap(np.clip(grid_result.grid[..., 0] / max(1, raw.shape[1]) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)) if grid_result is not None and grid_result.grid is not None else None,
            "fusion_preview": _rgb(fusion_result.image) if fusion_result is not None and fusion_result.image is not None else None,
            "original_gallery": [x for x in originals if x is not None],
            "aligned_gallery": aligned_gallery, "weight_gallery": weight_gallery,
            "quality_gallery": quality_gallery,
            "frame_indices": diagnostics["frame_indices_1_based"], "rejected": diagnostics["rejected_1_based"],
            "diagnostics": diagnostics, "downloads": downloads, "ocr_text": ocr_text,
        }
    except Exception as exc:  # noqa: BLE001 - keep unexpected pipeline errors inside the UI boundary.
        return _error("PROCESSING_FAILED", f"处理失败（{type(exc).__name__}）。", (time.perf_counter() - started) * 1000)
    finally:
        temp.cleanup()
