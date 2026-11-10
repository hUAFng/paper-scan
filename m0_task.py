"""M0 统一读图 / 三连输出 / 版本存档 / 参数记录

用法：
    py m0_task.py data/raw/1_slant.jpg
    py m0_task.py data/raw/1_shadow.jpg --version v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


# 返回本版本的默认参数
def default_params(target_width: int = 800) -> dict:
    return {
        "version": "v0",
        "target_width": target_width,
        "read_flag": "IMREAD_COLOR",
        "gray_order": "BGR2GRAY",
        "steps": ["load_image", "to_gray", "resize_to_width", "placeholder_result"],
    }


# 读取一张图，并做一次显式校验后返回 BGR 三通道 uint8
def load_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File exists but cannot decode image")
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# 按长边缩放到 target_width，保持长宽比
# OpenCV 形状是 (高, 宽)，cv2.resize 的 dsize 是 (宽, 高)，顺序相反
def resize_to_width(gray: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        raise ValueError(f"target_width must be positive, got {target_width}")
    h, w = gray.shape[:2]
    long_edge = max(h, w)
    if long_edge <= target_width:
        return gray.copy()
    scale = target_width / long_edge
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def placeholder_result(middle: np.ndarray) -> np.ndarray:
    return middle.copy()


def run_dir_for(version: str, stem: str) -> Path:
    if not version or not version.strip():
        raise ValueError("version is empty")
    if not stem or not stem.strip():
        raise ValueError("stem is empty")
    run_dir = PROJECT_ROOT / "runs" / version / stem
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_image(path: Path, img: np.ndarray) -> None:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        flags = [cv2.IMWRITE_JPEG_QUALITY, 95]
    else:
        flags = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, flags)
    if not ok:
        raise ValueError(f"Failed to encode image to {ext}")
    path.write_bytes(buf.tobytes())

# 原图字节复制，保留原扩展名。
def _copy_origin(input_path: Path, run_dir: Path) -> Path:
    suffix = input_path.suffix.lower() or ".jpg"
    dest = run_dir / f"origin{suffix}"
    shutil.copyfile(input_path, dest)
    return dest


def save_outputs(
    run_dir: Path,
    origin: np.ndarray,
    middle: np.ndarray,
    result: np.ndarray,
    params: dict,
    input_path: Path,
    proc_ms: float,
) -> dict:

    t_io = time.perf_counter()

    origin_file = _copy_origin(input_path, run_dir)
    _write_image(run_dir / "middle.png", middle)
    # 结果栏是唯一要被判读的产物，必须无损（JPEG q95 会让细笔画掉 9 个灰阶）
    _write_image(run_dir / "result.png", result)

    io_ms = (time.perf_counter() - t_io) * 1000.0

    try:
        input_rel = str(input_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        input_rel = str(input_path.resolve())

    record = {
        **params,
        "input_name": input_path.name,
        "input_path": input_rel,
        "input_shape": [origin.shape[0], origin.shape[1]],
        "input_channels": int(origin.shape[2]) if origin.ndim == 3 else 1,
        "origin_file": origin_file.name,
        "middle_shape": [middle.shape[0], middle.shape[1]],
        "result_shape": [result.shape[0], result.shape[1]],
        "proc_ms": round(float(proc_ms), 2),
        "io_ms": round(float(io_ms), 2),
    }

    (run_dir / "params.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    w_m, h_m = middle.shape[1], middle.shape[0]
    steps_txt = ",".join(record["steps"]) or "none"
    line = (
        f"version={record['version']} "
        f"input={input_path.name} "
        f"middle={w_m}x{h_m} "
        f"steps={steps_txt} "
        f"proc_ms={record['proc_ms']} "
        f"io_ms={record['io_ms']}"
    )
    (run_dir / "output.txt").write_text(line + "\n", encoding="utf-8", newline="\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M0：读图 → 三连输出 → 参数落盘")
    parser.add_argument("image", type=Path, help="输入图片路径")
    parser.add_argument("--version", default="v0", help="版本目录名，默认 v0")
    parser.add_argument("--width", type=int, default=800, help="中间图长边像素，默认 800")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()

    params = default_params(args.width)
    params["version"] = args.version

    origin = load_image(args.image)
    gray = to_gray(origin)
    middle = resize_to_width(gray, params["target_width"])
    result = placeholder_result(middle)

    # 只量计算，不含落盘；落盘耗时由 save_outputs 自己量成 io_ms
    proc_ms = (time.perf_counter() - t0) * 1000.0

    run_dir = run_dir_for(params["version"], args.image.stem)
    record = save_outputs(run_dir, origin, middle, result, params, args.image, proc_ms)

    print(
        f"[{record['version']}] {record['input_name']} "
        f"origin={origin.shape[1]}x{origin.shape[0]} "
        f"middle={middle.shape[1]}x{middle.shape[0]} "
        f"steps={','.join(record['steps'])} "
        f"proc_ms={record['proc_ms']} io_ms={record['io_ms']} "
        f"-> {run_dir.relative_to(PROJECT_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
