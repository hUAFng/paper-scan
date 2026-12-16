"""曲面展平四路对比实验（PROJECT_PLAN §3.1 / §8.1 / E01）。

用法：
    .venv\\Scripts\\python.exe -m experiments.dewarp.run_compare
    .venv\\Scripts\\python.exe experiments\\dewarp\\run_compare.py

在 data/raw 六张真图 + 脚本内固定种子确定性生成的带真值合成图上跑：
  A 原图（直通）
  B 平面透视校正：core.quad.detect_page + core.scan.warp（拒识如实记失败）
  C 传统展平：dewarp_document(image, method="traditional")
  D 预训练模型展平：dewarp_document(image, method="model")，
    shrink=1.0 与 shrink=1.12 各记一组

输入分辨率统一沿用 app.scan_one 口径：core.scan.load_and_resize(..., width=1440,
color=True)，即长边封顶 1440 px、不放大；合成图直接生成 1080×1440（宽×高）。

测量口径：
  - 文字行直线度：真图没有人工标注基线，明确写 N/A，不用算法自检线条冒充；
    合成图使用脚本内已知的真值基线点（输入像素坐标），按
    evaluation.dewarp_metrics.lines_straightness 计算输出图高度归一化残差。
    A 用恒等映射；B 用 scan.warp 返回的输入→输出单应矩阵 H；
    C/D 通过输出→输入反向网格 grid 数值反演（Newton + 双线性插值）求输出坐标。
  - CER：当前环境没有 OCR 引擎和人工参考文本，一律写 N/A；保留
    evaluation.dewarp_metrics.compute_cer 接口，不编造数字。
  - 耗时：每路重复 5 次取中位数（墙钟毫秒）。模型首次加载单独做一次预热并
    记录，5 次重复均为会话已缓存后的稳态耗时。

结果写入 experiments/dewarp/result_compare.json 与 result_compare.md。
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:          # 支持直接运行 experiments/dewarp/run_compare.py
    sys.path.insert(0, str(ROOT))

from core import quad, scan
from core.dewarp.pipeline import dewarp_document
from core.dewarp.uvdoc import MODEL_PATH
from evaluation.dewarp_metrics import (
    compute_cer,
    lines_straightness,
    summarize_times,
)

RAW_DIR = ROOT / "data" / "raw"
HERE = Path(__file__).resolve().parent
RESULT_JSON = HERE / "result_compare.json"
RESULT_MD = HERE / "result_compare.md"

WIDTH = 1440                 # 与 app.scan_one 一致：长边封顶，不放大
REPEATS = 5                  # 每路重复次数，取中位数
SEED = 20261216              # 合成真值图固定随机种子
MODEL_SHRINKS = (1.0, 1.12)
IM_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 合成真值图：1080×1440（宽×高）纵向纸面，长边与真图统一为 1440。
# 页面四边保持直线（外侧 5% 过渡到 0 位移），内部文字行按纵向位移场弯曲，
# 这样透视校正仍可找到纸张四角，而只有非线性展平能拉直文字行。
SYNTH_ID = "synth_curl"
SYNTH_W, SYNTH_H = 1080, 1440
PAGE_X0, PAGE_X1 = 100, 980
PAGE_Y0, PAGE_Y1 = 140, 1300
TEXT_X0, TEXT_X1 = 165, 915
TEXT_TOP, LINE_GAP = 255, 90
SYNTH_N_LINES = 10
SYNTH_POINTS_PER_LINE = 21
SYNTH_AMP_PX = 34.0

TEXT_LINES = (
    "The quick brown fox jumps over the lazy dog.",
    "Document unwarping demo 0123456789 abcdef.",
    "Printed line for curl estimation and test.",
)

DIAG_KEYS = (
    "method",
    "model",
    "model_path",
    "detected_text_lines",
    "curve_degree",
    "max_abs_shift_px",
    "shift_clamped",
    "valid_ratio",
    "image_shape",
    "output_size",
    "shrink",
    "model_load_ms",
    "session_cached",
    "grid_warp_mean",
    "runtime",
    "model_grid_size",
    "model_exists",
    "model_input_size",
    "has_valid_mask",
    "detect_status",
    "clusters",
    "candidates",
    "score",
)

METHOD_ORDER = (
    ("original", "A 原图"),
    ("perspective", "B 平面透视校正"),
    ("traditional", "C 传统展平"),
    ("model_shrink_1.0", "D 模型展平 shrink=1.0"),
    ("model_shrink_1.12", "D 模型展平 shrink=1.12"),
)


# ------------------------------------------------------------------ 通用小工具


def _jsonable(value):
    """递归转成 json 可序列化的普通 Python 类型。"""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fvalue = float(value)
        return fvalue if math.isfinite(fvalue) else None
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _fmt_num(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_ratio(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _md_escape(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _select_diag(result) -> dict:
    diag = getattr(result, "diagnostics", None) or {}
    return {key: _jsonable(diag[key]) for key in DIAG_KEYS if key in diag}


def _cer_or_na(reference: str | None, hypothesis: str | None, reason: str) -> dict:
    """CER 接口：已有 evaluation.dewarp_metrics.compute_cer，缺参考/识别文本时写 N/A。"""
    if reference is None or hypothesis is None:
        return {"status": "N/A", "value": None, "reason": reason}
    if not str(reference).strip() or not str(hypothesis).strip():
        return {"status": "N/A", "value": None, "reason": reason}
    return {
        "status": "ok",
        "value": _jsonable(compute_cer(str(reference), str(hypothesis))),
        "reason": "evaluation.dewarp_metrics.compute_cer",
    }


def _failure_attribution(method_key: str, outcome: dict) -> str | None:
    """失败样本一句归因（可选要求 §4）。"""
    if outcome.get("success"):
        return None
    message = str(outcome.get("message", ""))
    if method_key == "perspective":
        status = (outcome.get("diagnostics") or {}).get("detect_status", "insufficient")
        return f"原图拒识：quad.detect_page status={status}（{message}）"
    if "文字行不足" in message or "文字行" in message:
        return f"文字行不足：{message}"
    if "权重" in message or "onnxruntime" in message or "模型" in message:
        return f"模型不可用/推理失败：{message}"
    return f"处理失败：{message}"


# ------------------------------------------------------------------ 合成真值图


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _synth_shift(x, y):
    """合成图的纵向位移场（像素）：四边为 0，内部随 x 呈 sin 弓形。"""
    u = (x - PAGE_X0) / float(PAGE_X1 - PAGE_X0)
    v = (y - PAGE_Y0) / float(PAGE_Y1 - PAGE_Y0)
    inside = (
        (x > PAGE_X0)
        & (x < PAGE_X1)
        & (y > PAGE_Y0)
        & (y < PAGE_Y1)
    )
    env_x = np.sin(np.pi * np.clip(u, 0.0, 1.0))
    amp_y = 0.78 + 0.44 * np.clip(v, 0.0, 1.0)
    fade_y = _smoothstep((v - 0.05) / 0.05) * _smoothstep((0.95 - v) / 0.05)
    shift = SYNTH_AMP_PX * env_x * amp_y * fade_y
    return np.where(inside, shift, 0.0)


def _synth_truth_points() -> list[np.ndarray]:
    """输入坐标系下的真值文字行基线点（由平直基线经已知前向位移得到）。"""
    xs = np.linspace(TEXT_X0, TEXT_X1, SYNTH_POINTS_PER_LINE, dtype=np.float64)
    lines: list[np.ndarray] = []
    for i in range(SYNTH_N_LINES):
        y_flat = float(TEXT_TOP + i * LINE_GAP)
        ys = y_flat + _synth_shift(xs, np.full_like(xs, y_flat))
        lines.append(np.stack([xs, ys], axis=-1))
    return lines


def synth_curled_page(seed: int = SEED) -> tuple[np.ndarray, list[np.ndarray]]:
    """确定性生成带真值基线点的弯曲纸面图（BGR uint8，1080×1440）。"""
    rng = np.random.default_rng(seed)
    flat = np.full((SYNTH_H, SYNTH_W, 3), 58, dtype=np.uint8)
    paper = np.full((PAGE_Y1 - PAGE_Y0, PAGE_X1 - PAGE_X0, 3), 243, dtype=np.uint8)
    for i in range(SYNTH_N_LINES):
        text = f"{i + 1}. {TEXT_LINES[i % len(TEXT_LINES)]}"
        cv2.putText(
            paper,
            text,
            (TEXT_X0 - PAGE_X0, TEXT_TOP + i * LINE_GAP - PAGE_Y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (24, 24, 24),
            2,
            cv2.LINE_AA,
        )
    flat[PAGE_Y0:PAGE_Y1, PAGE_X0:PAGE_X1] = paper

    # 反向采样弯曲输入：对每个输入像素求解 y_f = y_in - shift(x_in, y_f)
    yy, xx = np.mgrid[0:SYNTH_H, 0:SYNTH_W].astype(np.float64)
    yf = yy.copy()
    for _ in range(8):
        yf = yy - _synth_shift(xx, yf)
    curved = cv2.remap(
        flat,
        xx.astype(np.float32),
        yf.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 轻微亮度梯度 + 固定种子噪声，模拟拍摄条件（不改变真值点定义）
    grad = np.linspace(1.02, 0.96, SYNTH_H, dtype=np.float32)[:, None, None]
    noise = rng.normal(0.0, 1.4, size=(SYNTH_H, SYNTH_W, 1))
    curved_f = curved.astype(np.float32) * grad + noise
    image = np.clip(curved_f, 0.0, 255.0).astype(np.uint8)
    return image, _synth_truth_points()


# ------------------------------------------------------------------ 各路执行


def _perspective_valid_ratio(H, in_hw, out_hw) -> float:
    """透视输出中落入原图范围的像素占比（近似 scan.warp 的边界填充情况）。"""
    h, w = in_hw
    oh, ow = out_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(
        mask,
        H,
        (ow, oh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return float((warped_mask > 0).mean())


def _run_perspective(image: np.ndarray) -> dict:
    """B 路：quad.detect_page 找四角 + scan.warp 透视校正。"""
    h, w = image.shape[:2]
    try:
        det = quad.detect_page(image) or {}
    except Exception as exc:  # noqa: BLE001 - 实验脚本把单路异常记为失败
        return {
            "success": False,
            "image": None,
            "grid": None,
            "H": None,
            "message": f"detect_page 异常: {type(exc).__name__}: {exc}",
            "diagnostics": {"detect_status": "error"},
        }
    corners = det.get("corners")
    diag = {
        "detect_status": str(det.get("status", "insufficient")),
        "clusters": det.get("clusters"),
        "candidates": det.get("candidates"),
        "score": det.get("score"),
    }
    if det.get("status") != "ok" or corners is None:
        return {
            "success": False,
            "image": None,
            "grid": None,
            "H": None,
            "message": (
                "detect_page 未检测到有效纸张四角"
                f"（status={diag['detect_status']}，既有拒识情况）"
            ),
            "diagnostics": diag,
        }
    try:
        quad_px = np.asarray(corners, dtype=np.float32).reshape(-1, 2) * np.array(
            [w, h], dtype=np.float32
        )
        warped, H = scan.warp(image, quad_px, return_h=True)
    except Exception as exc:  # noqa: BLE001 - 实验脚本把单路异常记为失败
        return {
            "success": False,
            "image": None,
            "grid": None,
            "H": None,
            "message": f"scan.warp 异常: {type(exc).__name__}: {exc}",
            "diagnostics": {**diag, "detect_status": "warp_error"},
        }
    oh, ow = warped.shape[:2]
    valid_ratio = _perspective_valid_ratio(H, (h, w), (oh, ow))
    return {
        "success": True,
        "image": warped,
        "grid": None,
        "H": np.asarray(H, dtype=np.float64),
        "message": "ok: detect_page + scan.warp",
        "diagnostics": {**diag, "valid_ratio": valid_ratio},
    }


def _run_once(image: np.ndarray, method_key: str) -> dict:
    """执行一路并记录墙钟耗时；结果保持原样，不做任何伪造。"""
    t0 = time.perf_counter()
    try:
        if method_key == "original":
            h, w = image.shape[:2]
            outcome = {
                "success": True,
                "image": image,
                "grid": None,
                "message": "ok: 原图直通（未处理）",
                "diagnostics": {
                    "valid_ratio": 1.0,
                    "image_shape": [h, w, image.shape[2]],
                    "output_size": [w, h],
                },
            }
        elif method_key == "perspective":
            outcome = _run_perspective(image)
        elif method_key == "traditional":
            result = dewarp_document(image, method="traditional")
            outcome = {
                "success": bool(result.success),
                "image": result.image,
                "grid": result.grid,
                "message": str(result.message),
                "diagnostics": _select_diag(result),
                "result_elapsed_ms": float(result.elapsed_ms),
            }
        elif method_key.startswith("model_shrink_"):
            shrink = float(method_key[len("model_shrink_"):])
            result = dewarp_document(image, method="model", shrink=shrink)
            outcome = {
                "success": bool(result.success),
                "image": result.image,
                "grid": result.grid,
                "message": str(result.message),
                "diagnostics": _select_diag(result),
                "result_elapsed_ms": float(result.elapsed_ms),
            }
        else:
            raise ValueError(f"未知方法: {method_key}")
    except Exception as exc:  # noqa: BLE001 - 单路异常记为失败，不中断整轮实验
        outcome = {
            "success": False,
            "image": None,
            "grid": None,
            "message": f"运行异常: {type(exc).__name__}: {exc}",
            "diagnostics": {},
        }
    outcome["wall_ms"] = float((time.perf_counter() - t0) * 1000.0)
    return outcome


def _benchmark(image: np.ndarray, method_key: str, repeats: int = REPEATS) -> tuple[dict, dict]:
    """重复运行取耗时中位数；返回 (代表 outcome, 耗时汇总)。"""
    outcomes = [_run_once(image, method_key) for _ in range(repeats)]
    times = [o["wall_ms"] for o in outcomes]
    summary = summarize_times(times)
    summary["samples"] = [round(float(v), 3) for v in times]
    summary["repeats"] = repeats
    summary["includes_model_first_load"] = False
    representative = outcomes[0]
    representative["repeat_successes"] = sum(1 for o in outcomes if o["success"])
    return representative, summary


# ------------------------------------------------------------------ 合成真值点映射


def _sample_grid(grid: np.ndarray, x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """双线性采样反向网格并返回 (值, d/dx, d/dy)。"""
    gh, gw = grid.shape[:2]
    x0 = min(max(math.floor(x), 0), max(gw - 2, 0))
    y0 = min(max(math.floor(y), 0), max(gh - 2, 0))
    x1 = min(x0 + 1, gw - 1)
    y1 = min(y0 + 1, gh - 1)
    fx = x - x0 if gw > 1 else 0.0
    fy = y - y0 if gh > 1 else 0.0
    g00 = grid[y0, x0].astype(np.float64)
    g10 = grid[y0, x1].astype(np.float64)
    g01 = grid[y1, x0].astype(np.float64)
    g11 = grid[y1, x1].astype(np.float64)
    val = (
        (1.0 - fx) * (1.0 - fy) * g00
        + fx * (1.0 - fy) * g10
        + (1.0 - fx) * fy * g01
        + fx * fy * g11
    )
    ddx = (1.0 - fy) * (g10 - g00) + fy * (g11 - g01)
    ddy = (1.0 - fx) * (g01 - g00) + fx * (g11 - g10)
    return val, ddx, ddy


def _invert_grid_point(
    grid: np.ndarray,
    target: np.ndarray,
    guess: np.ndarray,
    tol: float = 1e-3,
    max_iter: int = 60,
) -> tuple[np.ndarray | None, float]:
    """求解 grid(p_out) = target（输入坐标），返回 (输出坐标, 最终残差 px)。"""
    gh, gw = grid.shape[:2]
    x = float(guess[0])
    y = float(guess[1])
    target = np.asarray(target, dtype=np.float64)
    err = float("inf")
    for _ in range(max_iter):
        if not (0.0 <= x <= gw - 1.0 and 0.0 <= y <= gh - 1.0):
            return None, err
        val, ddx, ddy = _sample_grid(grid, x, y)
        residual = val - target
        err = float(np.hypot(residual[0], residual[1]))
        if err <= tol:
            return np.array([x, y], dtype=np.float64), err
        jac = np.column_stack([ddx, ddy])
        det = jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]
        if abs(det) < 1e-12:
            break
        step = np.linalg.solve(jac, residual)
        step_norm = float(np.hypot(step[0], step[1]))
        if step_norm > 200.0:
            step *= 200.0 / step_norm
        alpha = 1.0
        accepted = False
        for _ in range(20):
            nx = x - alpha * step[0]
            ny = y - alpha * step[1]
            if 0.0 <= nx <= gw - 1.0 and 0.0 <= ny <= gh - 1.0:
                nval, _, _ = _sample_grid(grid, nx, ny)
                nerr = float(np.hypot(nval[0] - target[0], nval[1] - target[1]))
                if nerr < err:
                    x, y = nx, ny
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break
    if err <= 1e-2:
        return np.array([x, y], dtype=np.float64), err
    return None, err


def _map_truth_lines_grid(
    truth_lines: list[np.ndarray],
    grid: np.ndarray,
    input_hw: tuple[int, int],
    output_hw: tuple[int, int],
) -> tuple[list[np.ndarray], dict]:
    """通过输出→输入反向网格反演，把输入真值点映射到输出坐标。"""
    ih, iw = input_hw
    oh, ow = output_hw
    sx = (ow - 1) / float(max(iw - 1, 1))
    sy = (oh - 1) / float(max(ih - 1, 1))
    mapped_lines: list[np.ndarray] = []
    points_total = 0
    points_mapped = 0
    max_residual = 0.0
    for line in truth_lines:
        mapped: list[np.ndarray] = []
        for pt in line:
            points_total += 1
            guess = np.array([pt[0] * sx, pt[1] * sy], dtype=np.float64)
            found, err = _invert_grid_point(grid, pt, guess)
            if found is not None:
                mapped.append(found)
                points_mapped += 1
                max_residual = max(max_residual, err)
        if mapped:
            mapped_lines.append(np.asarray(mapped, dtype=np.float64))
    info = {
        "points_total": points_total,
        "points_mapped": points_mapped,
        "max_inverse_residual_px": max_residual,
    }
    return mapped_lines, info


def _compute_straightness(
    method_key: str,
    outcome: dict,
    truth_lines: list[np.ndarray],
    input_hw: tuple[int, int],
) -> dict:
    """按 evaluation.dewarp_metrics.lines_straightness 计算合成图直线度。"""
    base = {
        "metric": "evaluation.dewarp_metrics.lines_straightness",
        "definition": "每行基线点正交最小二乘拟合后的垂直距离 RMS / 输出图高度（越小越直）",
    }
    if not outcome.get("success") or outcome.get("image") is None:
        return {
            **base,
            "status": "N/A",
            "reason": f"该路失败，无输出图/映射可用：{outcome.get('message', '')}",
        }
    out_h, out_w = outcome["image"].shape[:2]
    points_total = sys.maxsize
    points_mapped = 0
    mapping_note = ""
    if method_key == "original":
        mapped_lines = [np.asarray(line, dtype=np.float64) for line in truth_lines]
        mapping_note = "A 原图直通：输入坐标恒等映射"
        points_total = sum(len(line) for line in truth_lines)
        points_mapped = points_total
    elif method_key == "perspective":
        H = outcome.get("H")
        if H is None:
            return {**base, "status": "N/A", "reason": "缺少透视单应矩阵 H"}
        mapped_lines = []
        points_total = 0
        for line in truth_lines:
            pts = np.asarray(line, dtype=np.float64).reshape(-1, 1, 2)
            out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
            mapped_lines.append(out)
            points_total += len(out)
        points_mapped = points_total
        mapping_note = "B 透视校正：用 scan.warp 返回的输入→输出单应矩阵 H 做 perspectiveTransform"
    elif method_key in ("traditional",) or method_key.startswith("model_shrink_"):
        grid = outcome.get("grid")
        if grid is None:
            return {**base, "status": "N/A", "reason": "该路未返回采样网格 grid"}
        mapped_lines, info = _map_truth_lines_grid(
            truth_lines, np.asarray(grid, dtype=np.float64), input_hw, (out_h, out_w)
        )
        points_total = info["points_total"]
        points_mapped = info["points_mapped"]
        mapping_note = (
            "C/D 展平：对每行真值输入点求解 grid(x_out, y_out)=(x_in, y_in) "
            "（输出→输入反向网格的 Newton+双线性数值反演），得到输出坐标；"
            f"反演最大残差 {info['max_inverse_residual_px']:.4g} px"
        )
    else:
        return {**base, "status": "N/A", "reason": f"未知方法 {method_key}"}

    used_lines = [
        line for line in mapped_lines
        if line.ndim == 2 and line.shape[0] >= 2
    ]
    if not used_lines:
        return {
            **base,
            "status": "N/A",
            "reason": "有效映射点不足，无法计算直线度",
            "mapping": mapping_note,
            "image_height": int(out_h),
            "lines_total": len(truth_lines),
            "lines_used": 0,
            "points_total": int(points_total),
            "points_mapped": int(points_mapped),
        }
    result = lines_straightness(used_lines, float(out_h))
    per_line = [float(v) for v in result["per_line"]]
    mean = float(result["mean"])
    return {
        **base,
        "status": "ok" if math.isfinite(mean) else "N/A",
        "mapping": mapping_note,
        "image_height": int(out_h),
        "lines_total": len(truth_lines),
        "lines_used": len(used_lines),
        "points_total": int(points_total),
        "points_mapped": int(points_mapped),
        "mean": mean if math.isfinite(mean) else None,
        "per_line": per_line,
    }


# ------------------------------------------------------------------ 环境与数据


def list_raw_images() -> list[Path]:
    if not RAW_DIR.is_dir():
        return []
    return sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IM_EXTS
    )


def _dependency_versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "cv2": cv2.__version__,
        "numpy": np.__version__,
    }
    try:                              # 懒导入，与 uvdoc 保持一致
        import onnxruntime as ort
        versions["onnxruntime"] = getattr(ort, "__version__", "unknown")
    except Exception:  # noqa: BLE001 - 缺少依赖时如实记录
        versions["onnxruntime"] = "not installed"
    return versions


def _environment_info() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "versions": _dependency_versions(),
        "model_weights_present": bool(MODEL_PATH.is_file()),
    }


def _measure_model_first_load(first_image: np.ndarray, image_name: str) -> dict:
    """单独记录一次模型首次加载（包含 onnxruntime 会话加载），不计入 5 次稳态中位数。"""
    outcome = _run_once(first_image, "model_shrink_1.0")
    diag = outcome.get("diagnostics") or {}
    return {
        "image": image_name,
        "method": "model_shrink_1.0",
        "success": bool(outcome["success"]),
        "message": str(outcome["message"]),
        "wall_ms": round(float(outcome["wall_ms"]), 2),
        "elapsed_ms": round(float(outcome.get("result_elapsed_ms", float("nan"))), 2)
        if "result_elapsed_ms" in outcome
        else None,
        "model_load_ms": diag.get("model_load_ms"),
        "session_cached": diag.get("session_cached"),
        "note": (
            "进程内首次调用 UVDoc 的墙钟耗时，包含 onnxruntime 懒导入与会话加载；"
            "diagnostics.model_load_ms 仅计会话加载。后续 5 次重复均为缓存命中"
        ),
    }


# ------------------------------------------------------------------ 行构造


def _build_row(
    image_name: str,
    kind: str,
    input_shape: tuple[int, int, int],
    method_key: str,
    label: str,
    outcome: dict,
    timing: dict,
    straightness: dict,
    cer: dict,
) -> dict:
    image = outcome.get("image")
    if outcome.get("success") and image is not None:
        oh, ow = image.shape[:2]
        output_size = [int(ow), int(oh)]
    else:
        output_size = None
    diag = outcome.get("diagnostics") or {}
    valid_ratio = diag.get("valid_ratio")
    return {
        "image": image_name,
        "kind": kind,
        "input_shape_hwc": [int(v) for v in input_shape],
        "method": method_key,
        "label": label,
        "success": bool(outcome.get("success")),
        "output_size": output_size,
        "valid_ratio": _jsonable(valid_ratio) if valid_ratio is not None else None,
        "message": str(outcome.get("message", "")),
        "failure_attribution": _failure_attribution(method_key, outcome),
        "timing_ms": _jsonable(timing),
        "diagnostics": _jsonable(diag),
        "straightness": _jsonable(straightness),
        "cer": _jsonable(cer),
        "repeat_successes": int(outcome.get("repeat_successes", 0)),
    }


def run_all() -> dict:
    images = list_raw_images()
    if not images:
        raise RuntimeError(f"未找到 data/raw 真图: {RAW_DIR}")

    # 先加载第一张真图，单独测量模型首次加载并预热会话
    first_bgr = scan.load_and_resize(images[0], width=WIDTH, color=True)
    model_first_load = _measure_model_first_load(first_bgr, images[0].name)

    rows: list[dict] = []
    synth_image, synth_truth = synth_curled_page(SEED)

    real_cer_reason = (
        "当前环境没有 OCR 引擎，也没有人工参考文本；"
        "保留 evaluation.dewarp_metrics.compute_cer 接口，不编造数字"
    )
    synth_cer_reason = (
        "当前环境没有 OCR 引擎，无法从输出图得到识别文本；"
        "合成图参考文本已知但缺少 hypothesis，保留 compute_cer 接口，不编造数字"
    )
    real_straightness = {
        "status": "N/A",
        "reason": (
            "data/raw 真图没有人工标注的文字行基线真值；"
            "按任务要求不用算法自检线条冒充，不计算直线度"
        ),
    }

    # 真图
    for path in images:
        bgr = scan.load_and_resize(path, width=WIDTH, color=True)
        h, w = bgr.shape[:2]
        for method_key, label in METHOD_ORDER:
            outcome, timing = _benchmark(bgr, method_key)
            row = _build_row(
                path.name,
                "real",
                (h, w, bgr.shape[2]),
                method_key,
                label,
                outcome,
                timing,
                real_straightness,
                _cer_or_na(None, None, real_cer_reason),
            )
            rows.append(row)
            status = "ok" if row["success"] else "FAIL"
            print(
                f"[real] {path.name:24s} {method_key:18s} {status:4s} "
                f"median={timing['median']:.2f} ms "
                f"out={row['output_size']} {row['message']}",
                flush=True,
            )

    # 合成真值图
    sh, sw = synth_image.shape[:2]
    for method_key, label in METHOD_ORDER:
        outcome, timing = _benchmark(synth_image, method_key)
        straightness = _compute_straightness(
            method_key, outcome, synth_truth, (sh, sw)
        )
        row = _build_row(
            SYNTH_ID,
            "synthetic",
            (sh, sw, synth_image.shape[2]),
            method_key,
            label,
            outcome,
            timing,
            straightness,
            _cer_or_na(None, None, synth_cer_reason),
        )
        rows.append(row)
        status = "ok" if row["success"] else "FAIL"
        mean = straightness.get("mean")
        print(
            f"[synth] {SYNTH_ID:24s} {method_key:18s} {status:4s} "
            f"median={timing['median']:.2f} ms "
            f"straightness={_fmt_num(mean, 6)} {row['message']}",
            flush=True,
        )

    payload = {
        "generated_by": "experiments/dewarp/run_compare.py",
        "experiment": "E01 曲面展平四路对比",
        "seed": SEED,
        "elapsed_unit": "ms",
        "output_size_format": "[width, height]",
        "input_shape_format": "[height, width, channels]",
        "input_resolution": {
            "convention": (
                "沿用 app.scan_one 口径：core.scan.load_and_resize(path, width=1440, "
                "color=True) 长边封顶 1440 px、不放大"
            ),
            "long_edge_cap": WIDTH,
            "real_loader": "core.scan.load_and_resize(path, width=1440, color=True)",
            "synthetic_shape_hw": [SYNTH_H, SYNTH_W],
        },
        "synthetic": {
            "id": SYNTH_ID,
            "seed": SEED,
            "shape_hw": [SYNTH_H, SYNTH_W],
            "page_rect_xyxy": [PAGE_X0, PAGE_Y0, PAGE_X1, PAGE_Y1],
            "lines": SYNTH_N_LINES,
            "points_per_line": SYNTH_POINTS_PER_LINE,
            "amplitude_px": SYNTH_AMP_PX,
            "description": (
                "1080×1440 纸面合成图：平直文字行经已知纵向位移场 "
                "shift(x,y)=34*sin(pi*u)*(0.78+0.44*v)*fade_y 前向映射后生成弯曲输入，"
                "四边位移为 0（fade 在页面上下 5% 过渡），再叠加固定种子亮度梯度与噪声；"
                "真值基线点 = 平直基线上的 21 个采样点经同一前向位移得到，位于输入图像素坐标。"
            ),
        },
        "repeats": REPEATS,
        "timing_note": (
            "耗时均为墙钟毫秒，每路重复 5 次取中位数（summarize_times）；"
            "模型首次加载单独在预热调用中记录一次（model_first_load，墙钟含 "
            "onnxruntime 懒导入与会话加载，diagnostics.model_load_ms 仅会话加载），"
            "之后 5 次重复均为 onnxruntime 会话缓存命中，因此表中模型耗时不包含首次加载。"
        ),
        "model_first_load": _jsonable(model_first_load),
        "straightness_note": (
            "直线度定义复用 evaluation.dewarp_metrics.lines_straightness"
            "（PCA/总体最小二乘拟合后的垂直距离 RMS / 输出图高度）；"
            "真图无人工基线真值，一律 N/A；合成图用脚本已知真值点并映射到各方法输出。"
        ),
        "cer_note": (
            "当前环境无 OCR 引擎和人工参考文本，所有行 CER 写 N/A；"
            "接口保留在 _cer_or_na / evaluation.dewarp_metrics.compute_cer，"
            "具备参考文本与识别文本后可直接计算。"
        ),
        "environment": _environment_info(),
        "rows": rows,
    }
    return _jsonable(payload)


# ------------------------------------------------------------------ 写出 JSON / MD


def write_json(payload: dict, path: Path) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _straightness_cell(row: dict) -> str:
    s = row["straightness"]
    if s.get("status") != "ok":
        return "N/A"
    return f"{_fmt_num(s.get('mean'), 6)} ({s.get('lines_used')}/{s.get('lines_total')} 行, " \
           f"{s.get('points_mapped')}/{s.get('points_total')} 点)"


def write_md(payload: dict, path: Path) -> None:
    env = payload["environment"]
    ver = env["versions"]
    first_load = payload["model_first_load"] or {}
    rows = payload["rows"]
    real_rows = [r for r in rows if r["kind"] == "real"]
    synth_rows = [r for r in rows if r["kind"] == "synthetic"]

    lines = [
        "# 曲面展平四路对比实验结果（E01）",
        "",
        (
            "本文件由 `experiments/dewarp/run_compare.py` 自动生成；"
            f"合成真值图固定随机种子 `SEED = {payload['seed']}`，在脚本内确定性生成，"
            "不向 `data/` 提交图片。所有数值为本次实测结果，未编造。"
        ),
        "",
        "## 实验环境与口径",
        "",
        (
            f"- 平台：`{env['platform']}`，`{env['machine']}`，CPU：`{env['processor']}`，"
            f"逻辑核心数 {env['cpu_count']}"
        ),
        (
            f"- 版本：Python `{ver['python']}`，OpenCV `{ver['cv2']}`，"
            f"NumPy `{ver['numpy']}`，onnxruntime `{ver.get('onnxruntime')}`"
        ),
        f"- 模型权重存在：`{env['model_weights_present']}`",
        (
            f"- 输入分辨率：{payload['input_resolution']['convention']}；"
            f"真图长边封顶 {WIDTH} px，合成图尺寸 {SYNTH_W}×{SYNTH_H}（宽×高）"
        ),
        f"- 耗时：{payload['timing_note']}",
        (
            f"- 模型首次加载预热：图片 `{first_load.get('image')}`，墙钟 "
            f"{_fmt_num(first_load.get('wall_ms'), 2)} ms（含 onnxruntime 懒导入），"
            f"诊断 model_load_ms={_fmt_num(first_load.get('model_load_ms'), 2)} ms（仅会话加载），"
            f"session_cached={first_load.get('session_cached')}，"
            f"success={first_load.get('success')}"
        ),
        f"- 直线度口径：{payload['straightness_note']}",
        f"- CER 口径：{payload['cer_note']}",
        "",
        "## 真图结果（data/raw 六张）",
        "",
        "| 图片 | 方法 | success | 输出尺寸 (宽×高) | valid_ratio | 中位耗时 (ms) | message / 失败归因 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in real_rows:
        out = row["output_size"]
        out_txt = f"{out[0]}×{out[1]}" if out else "—"
        msg = row["message"]
        if row.get("failure_attribution"):
            msg = row["failure_attribution"]
        lines.append(
            f"| `{row['image']}` | {row['label']} | {row['success']} | {out_txt} | "
            f"{_fmt_ratio(row['valid_ratio'])} | "
            f"{_fmt_num(row['timing_ms']['median'], 2)} | {_md_escape(msg)} |"
        )

    lines += [
        "",
        (
            "真图直线度与 CER 均为 N/A：真图没有人工标注基线真值（不用算法自检线条冒充），"
            "且当前环境没有 OCR 引擎与人工参考文本。"
        ),
        "",
        "## 合成真值图结果",
        "",
        f"`{payload['synthetic']['id']}`：{payload['synthetic']['description']}",
        "",
        "| 方法 | success | 输出尺寸 (宽×高) | valid_ratio | 中位耗时 (ms) | 直线度 (RMS/高) | message |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in synth_rows:
        out = row["output_size"]
        out_txt = f"{out[0]}×{out[1]}" if out else "—"
        lines.append(
            f"| {row['label']} | {row['success']} | {out_txt} | "
            f"{_fmt_ratio(row['valid_ratio'])} | "
            f"{_fmt_num(row['timing_ms']['median'], 2)} | "
            f"{_straightness_cell(row)} | {_md_escape(row['message'])} |"
        )

    lines += ["", "### 合成图真值点映射说明", ""]
    for row in synth_rows:
        s = row["straightness"]
        if s.get("status") == "ok":
            lines.append(
                f"- {row['label']}：{s.get('mapping')}；输出高 {s.get('image_height')} px，"
                f"有效行 {s.get('lines_used')}/{s.get('lines_total')}，"
                f"映射点 {s.get('points_mapped')}/{s.get('points_total')}，"
                f"mean={_fmt_num(s.get('mean'), 6)}"
            )
        else:
            lines.append(f"- {row['label']}：N/A（{_md_escape(s.get('reason', ''))}）")

    failures = [r for r in rows if r.get("failure_attribution")]
    lines += ["", "## 失败样本归因", ""]
    if failures:
        for row in failures:
            lines.append(
                f"- `{row['image']}` / {row['label']}："
                f"{_md_escape(row['failure_attribution'])}"
            )
    else:
        lines.append("- 本次运行没有失败样本。")

    lines += [
        "",
        "## 耗时样本与诊断补充",
        "",
        (
            "表中耗时均为每路 5 次重复的墙钟中位数（ms）。"
            "下表给出每张图各路 5 次样本，便于查看波动。"
        ),
        "",
        "| 图片 | 方法 | 5 次样本 (ms) | 中位/均值 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        t = row["timing_ms"]
        samples = ", ".join(f"{float(v):.2f}" for v in t.get("samples", []))
        lines.append(
            f"| `{row['image']}` | {row['label']} | {samples} | "
            f"{_fmt_num(t.get('median'), 2)} / {_fmt_num(t.get('mean'), 2)} |"
        )

    lines += [
        "",
        "## 已知局限",
        "",
        "- 传统展平（C）只估计纵向位移场，不做横向非线性拉伸；文字行少于 3 行时直接失败。",
        (
            "- 模型展平（D）默认 `shrink=1.0` 忠实模型输出，可能把纸边推到画框外；"
            "`shrink=1.12` 可外扩采样范围保住纸边，代价是边缘拉伸。"
        ),
        (
            "- 合成图是受控的纵向位移场，不是真实纸张弯曲模型；"
            "其直线度只反映真值基线的几何拉直程度，不代表阅读效果或 OCR 准确率。"
        ),
        "- 真图没有人工基线真值与 OCR 参考文本，直线度和 CER 均为 N/A，未用自检线条或编造数字替代。",
        (
            "- 耗时受机器负载影响；模型耗时为 onnxruntime 会话缓存命中后的稳态值，"
            "首次加载耗时见上方单列记录。"
        ),
        "",
    ]
    _write_text(path, "\n".join(lines))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    payload = run_all()
    write_json(payload, RESULT_JSON)
    write_md(payload, RESULT_MD)
    print(f"[compare] 已写入: {RESULT_JSON}")
    print(f"[compare] 已写入: {RESULT_MD}")


if __name__ == "__main__":
    main()
