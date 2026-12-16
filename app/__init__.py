"""paper-scan 产品层的纯逻辑：输入枚举、调用 core、md5、落盘。

本模块不允许 import PySide6 —— `--no-gui` 路径必须能在没有 Qt 的情况下工作。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from core.const import DELIVER_LONG
from core.scan import PipelineFailure, run_pipeline

IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
MAX_FILES = 5
WIDTH = 1440
MODE = "gray"
# 0 = 不降噪。中值滤波会把 1 px 细笔画抹平：实测 k=3 让 lap900 从 657 掉到 478（-27%），
# 而增强链里已经有 unsharp，噪点本就不明显，收益抵不过代价。
K = 0


def md5_hex(img: np.ndarray) -> str:
    """与 core 完全同定义：对流水线返回的 ndarray 取像素 md5。"""
    return hashlib.md5(img.tobytes()).hexdigest()[:12]


def iter_inputs(target: Path, limit: int | None = MAX_FILES) -> tuple[list[Path], int]:
    """枚举输入。

    单文件 -> ([该文件], 0)。目录 -> 根下图片按名称码点序排序取前 limit 张
    （limit=None 表示全部），第二项为被忽略的张数。目录不存在抛 FileNotFoundError；
    0 张图片抛 ValueError。不递归、不进子目录。
    """
    target = Path(target)
    if target.is_file():
        return [target], 0
    if not target.is_dir():
        raise FileNotFoundError(f"路径不存在：{target}")

    files = sorted(
        (p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name,
    )
    if not files:
        raise ValueError(f"目录里没有图片：{target}")
    selected = files if limit is None else files[:limit]
    return selected, len(files) - len(selected)


def scan_one(
    path: Path, *, dewarp: str | None = None, shrink: float = 1.0
) -> tuple[np.ndarray | None, dict]:
    """调用固定参数的流水线（dewarp 默认关闭，保持原流程不变）。

    成功 -> (img, info)。失败 -> (None, info)，并写入 info["error"]
    （"detect" | "decode" | "dewarp" | "io"）与人读的 info["error_detail"]。
    SystemExit 继承自 BaseException，必须先于 Exception 捕获。
    """
    info: dict = {}
    try:
        img = run_pipeline(
            Path(path),
            corners=None,
            width=WIDTH,
            out_long=DELIVER_LONG,
            mode=MODE,
            k=K,
            auto=True,
            info=info,
            dewarp=dewarp,
            dewarp_shrink=shrink,
        )
        return img, info
    except SystemExit:
        info["error"] = "detect"
        info["error_detail"] = "找不到可信四角（自动找边失败）"
        return None, info
    except PipelineFailure as exc:
        info["error"] = exc.reason
        info["error_detail"] = exc.detail
        return None, info
    except FileNotFoundError as exc:
        info["error"] = "decode"
        info["error_detail"] = f"图片不存在：{exc}"
        return None, info
    except ValueError as exc:
        if "cannot decode" in str(exc):
            info["error"] = "decode"
            info["error_detail"] = "图片无法解码"
        else:
            info["error"] = "io"
            info["error_detail"] = f"处理失败：{exc}"
        return None, info
    except Exception as exc:
        info["error"] = "io"
        info["error_detail"] = f"处理失败：{exc}"
        return None, info


def build_meta(path: Path, img: np.ndarray, info: dict) -> dict:
    """构造落盘 json 的元数据；键与 core 的 params.json 同名同义，不加时间戳。"""
    meta = {
        "input": str(Path(path).resolve()),
        "corners": info.get("corners"),
        "width": WIDTH,
        # 采样封顶后实际长边可能小于 DELIVER_LONG（纸在输入图里没那么多像素），
        # 必须记真正生效的那个，否则 params.json 与实际产物尺寸对不上、无法复现
        "out_long": info.get("out_long", DELIVER_LONG),
        "native_long": info.get("native_long"),
        "mode": MODE,
        "k": K,
        "gamma": None,
        "shape": list(img.shape),
        "md5": md5_hex(img),
        "source": info.get("source"),
    }
    if "detect" in info:
        meta["detect"] = info["detect"]
    if "dewarp" in info:
        meta["dewarp"] = info["dewarp"]
    return meta


def save_result(img: np.ndarray, png_path: Path, meta: dict) -> Path:
    """写 PNG + 同名 json。

    统一走 imencode + tofile：cv2.imwrite 在中文路径下会静默失败。
    """
    png_path = Path(png_path)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("PNG 编码失败")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(png_path))

    json_path = png_path.with_suffix(".json")
    payload = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8", newline="\n")
    return png_path
