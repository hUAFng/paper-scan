"""展平可视化与合成失败案例分析（对应 PROJECT_PLAN §3.1）。

用法：
    .venv\\Scripts\\python.exe -m experiments.dewarp.run_visualize
    .venv\\Scripts\\python.exe experiments\\dewarp\\run_visualize.py

六张 data/raw 图（按宽 1440 载入为 BGR）分别跑到同一张输入图上：
  - 原图；
  - 透视校正：core.quad.detect_page(bgr) + core.scan.warp；
  - 传统展平：dewarp_document(bgr, method="traditional")；
  - UVDoc 模型展平：dewarp_document(bgr, method="model")。
每张图写出四联对比图、传统/模型网格叠加图、文字行基线叠加图。

另外在脚本内确定性合成三类失败案例（固定随机种子，不往 data/ 提交图片）：
折叠/折痕页、严重遮挡（大块黑块盖住文字）、纹理不足（近乎空白页），
传统与模型两路各跑一遍，把 success / message / 耗时 / 失败类型写入
experiments/dewarp/result_failure.json 与 result_failure.md（实际结果，不编造）。

产物目录 experiments/dewarp/out_viz/ 下的 *.png 已被 .gitignore 忽略：
    <stem>_compare.png            原图 / 透视校正 / 传统展平 / UVDoc 四联对比
    <stem>_grid_traditional.png   原图叠加传统展平采样网格
    <stem>_grid_model.png         原图叠加 UVDoc 采样网格
    <stem>_baseline.png           原图叠加检测到的文字行基线与拟合曲线
    failure_<case>_input.png      合成失败案例输入
    failure_<case>_compare.png    输入 / 传统 / UVDoc 对比（失败面板带原因）
    failure_<case>_<method>.png   成功时保存的单路展平结果
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:          # 支持直接运行 experiments/dewarp/run_visualize.py
    sys.path.insert(0, str(ROOT))

from core import quad, scan
from core.dewarp.pipeline import dewarp_document
from core.dewarp.traditional import (
    DETECT_MAX_SIDE,
    _binarize,
    _detect_text_lines,
)
from core.dewarp.uvdoc import MODEL_PATH
from core.dewarp.visualize import (
    draw_baseline,
    draw_grid,
    draw_result_strip,
)

RAW_DIR = ROOT / "data" / "raw"
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out_viz"
FAILURE_JSON = HERE / "result_failure.json"
FAILURE_MD = HERE / "result_failure.md"

WIDTH = 1440                  # 与 app.scan_one 固定宽度一致，六张图统一按此载入
COMPARE_HEIGHT = 720          # 四联图面板统一高度，控制文件体积
SEED = 20261216               # 合成失败案例固定种子
PAGE_H, PAGE_W = 1000, 800    # 合成失败案例页面尺寸
IM_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DIAG_KEYS = (
    "method",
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
)

TEXT_LINES = (
    "The quick brown fox jumps over the lazy dog.",
    "Document unwarping demo 0123456789 abcdef.",
    "Printed line for curl estimation and test.",
)


# ------------------------------------------------------------------ 通用小工具


def _ascii(text) -> str:
    return str(text).encode("ascii", errors="replace").decode("ascii")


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


def _write_png(path: Path, image: np.ndarray) -> None:
    """用 imencode + tofile 写 PNG，兼容中文路径。"""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {path}")
    buf.tofile(str(path))


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h == target_h:
        return image
    scale = target_h / float(max(h, 1))
    new_w = max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, target_h), interpolation=interp)


def _grid_step(grid: np.ndarray) -> int:
    gh, gw = grid.shape[:2]
    return max(1, max(gh, gw) // 20)


def _placeholder_panel(shape_hw, title: str, message: str) -> np.ndarray:
    """失败面板：灰底 + OpenCV 英文提示，方便在对比条里看出哪一路没出图。"""
    h = max(1, int(shape_hw[0]))
    w = max(1, int(shape_hw[1]))
    panel = np.full((h, w, 3), 238, dtype=np.uint8)
    title_scale = max(0.4, min(1.1, w / 900.0))
    msg_scale = max(0.35, min(0.62, w / 1400.0))
    cv2.putText(
        panel,
        _ascii(title)[:48],
        (24, max(30, h // 2 - 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_scale,
        (0, 0, 200),
        2,
        cv2.LINE_AA,
    )
    chunks = textwrap.wrap(_ascii(message), width=72) or [""]
    for i, chunk in enumerate(chunks[:3]):
        cv2.putText(
            panel,
            chunk[:76],
            (24, h // 2 + 22 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            msg_scale,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )
    return panel


def _select_diag(result) -> dict:
    diag = getattr(result, "diagnostics", None) or {}
    return {key: _jsonable(diag[key]) for key in DIAG_KEYS if key in diag}


def _call_dewarp(image: np.ndarray, method: str):
    """调用 dewarp_document 并返回 (result | None, 可序列化摘要)。"""
    t0 = time.perf_counter()
    try:
        result = dewarp_document(image, method=method)
    except Exception as exc:  # noqa: BLE001 - 实验脚本记录异常为失败，不让单路中断整轮
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return None, {
            "success": False,
            "message": f"运行异常: {type(exc).__name__}: {exc}",
            "elapsed_ms": round(wall_ms, 2),
            "wall_ms": round(wall_ms, 2),
            "diagnostics": {},
        }
    wall_ms = (time.perf_counter() - t0) * 1000.0
    summary = {
        "success": bool(result.success),
        "message": str(result.message),
        "elapsed_ms": round(float(result.elapsed_ms), 2),
        "wall_ms": round(wall_ms, 2),
        "diagnostics": _select_diag(result),
    }
    return result, summary


def _panel_for_result(result, summary: dict, label: str, fallback_shape) -> np.ndarray:
    if result is not None and result.success and result.image is not None:
        return result.image
    return _placeholder_panel(fallback_shape, f"{label} FAILED", summary["message"])


# ------------------------------------------------------------------ data/raw 六图可视化


def perspective_correct(bgr: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """透视校正：quad.detect_page(bgr) 找四角 + scan.warp 裁切拉正。"""
    h, w = bgr.shape[:2]
    t0 = time.perf_counter()
    try:
        det = quad.detect_page(bgr) or {}
    except Exception as exc:  # noqa: BLE001 - 单张图找边异常记为失败
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return None, {
            "status": "error",
            "message": f"detect_page 异常: {type(exc).__name__}: {exc}",
            "elapsed_ms": elapsed,
        }
    detect_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    corners = det.get("corners")
    if det.get("status") != "ok" or corners is None:
        return None, {
            "status": str(det.get("status", "insufficient")),
            "message": "detect_page 未检测到有效纸张四角（既有拒识情况）",
            "detect_ms": detect_ms,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    try:
        quad_px = np.asarray(corners, dtype=np.float32).reshape(-1, 2) * np.array(
            [w, h], dtype=np.float32
        )
        warped = scan.warp(bgr, quad_px)
    except Exception as exc:  # noqa: BLE001 - 单张图透视变换异常记为失败
        return None, {
            "status": "warp_error",
            "message": f"scan.warp 异常: {type(exc).__name__}: {exc}",
            "detect_ms": detect_ms,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    return warped, {
        "status": "ok",
        "message": "ok: detect_page + scan.warp",
        "detect_ms": detect_ms,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def detect_baselines(bgr: np.ndarray) -> list[np.ndarray]:
    """复用传统展平的检测步骤拿文字行基线点，坐标换算回输入图像素。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / float(max(h, w)))
    if scale < 1.0:
        dw = max(1, round(w * scale))
        dh = max(1, round(h * scale))
        gray_det = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        gray_det = gray
    binary = _binarize(gray_det, None)
    lines = _detect_text_lines(binary)
    if scale < 1.0:
        return [np.asarray(pts, dtype=np.float64) / scale for pts in lines]
    return [np.asarray(pts, dtype=np.float64) for pts in lines]


def list_raw_images() -> list[Path]:
    if not RAW_DIR.is_dir():
        return []
    return sorted(
        p for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IM_EXTS
    )


def run_raw_visualizations(out_dir: Path) -> list[dict]:
    rows = []
    for path in list_raw_images():
        stem = path.stem
        bgr = scan.load_and_resize(path, width=WIDTH, color=True)
        h, w = bgr.shape[:2]

        persp_img, persp_info = perspective_correct(bgr)
        trad_result, trad_summary = _call_dewarp(bgr, "traditional")
        model_result, model_summary = _call_dewarp(bgr, "model")
        baselines = detect_baselines(bgr)

        # 四联对比图
        if persp_img is not None:
            persp_panel = persp_img
        else:
            persp_panel = _placeholder_panel(
                (h, w), "PERSPECTIVE FAILED", persp_info.get("message", "")
            )
        trad_panel = _panel_for_result(trad_result, trad_summary, "Traditional", (h, w))
        model_panel = _panel_for_result(model_result, model_summary, "UVDoc model", (h, w))
        panels = [
            ("Original", _resize_to_height(bgr, COMPARE_HEIGHT)),
            ("Perspective", _resize_to_height(persp_panel, COMPARE_HEIGHT)),
            ("Traditional", _resize_to_height(trad_panel, COMPARE_HEIGHT)),
            ("UVDoc model", _resize_to_height(model_panel, COMPARE_HEIGHT)),
        ]
        compare = draw_result_strip(
            panels,
            padding=10,
            bg=(245, 245, 245),
            font_scale=1.0,
            thickness=2,
        )
        _write_png(out_dir / f"{stem}_compare.png", compare)

        # 网格叠加图（画在输入图的采样坐标系上）
        if trad_result is not None and trad_result.success and trad_result.grid is not None:
            trad_grid_img = draw_grid(
                bgr,
                trad_result.grid,
                step=_grid_step(trad_result.grid),
                color=(0, 255, 0),
                thickness=1,
            )
        else:
            trad_grid_img = _placeholder_panel(
                (h, w), "TRADITIONAL GRID UNAVAILABLE", trad_summary["message"]
            )
        _write_png(out_dir / f"{stem}_grid_traditional.png", trad_grid_img)

        if model_result is not None and model_result.success and model_result.grid is not None:
            model_grid_img = draw_grid(
                bgr,
                model_result.grid,
                step=_grid_step(model_result.grid),
                color=(0, 255, 0),
                thickness=1,
            )
        else:
            model_grid_img = _placeholder_panel(
                (h, w), "UVDOC GRID UNAVAILABLE", model_summary["message"]
            )
        _write_png(out_dir / f"{stem}_grid_model.png", model_grid_img)

        # 文字行基线叠加图
        baseline_img = draw_baseline(
            bgr,
            baselines,
            color=(0, 0, 255),
            thickness=2,
            radius=3,
            fit_curve=True,
            degree=2,
        )
        _write_png(out_dir / f"{stem}_baseline.png", baseline_img)

        row = {
            "image": path.name,
            "shape_hwc": [h, w, 3],
            "perspective": {
                "status": persp_info.get("status"),
                "success": persp_img is not None,
                "message": persp_info.get("message", ""),
                "elapsed_ms": persp_info.get("elapsed_ms"),
            },
            "traditional": trad_summary,
            "model": model_summary,
            "baseline_lines": len(baselines),
        }
        rows.append(row)
        print(
            f"[viz] {path.name}: perspective={persp_info.get('status')} "
            f"traditional={trad_summary['success']} ({trad_summary['elapsed_ms']:.0f} ms) "
            f"model={model_summary['success']} ({model_summary['elapsed_ms']:.0f} ms) "
            f"baselines={len(baselines)}"
        )
    return rows


# ------------------------------------------------------------------ 合成失败案例


def _blank_page(rng: np.random.Generator, base: int = 246) -> np.ndarray:
    """带轻微亮度梯度与固定种子噪声的合成纸面（BGR uint8）。"""
    page = np.full((PAGE_H, PAGE_W, 3), base, dtype=np.uint8)
    noise = rng.normal(0.0, 2.2, size=(PAGE_H, PAGE_W, 1))
    grad = np.linspace(1.0, 0.975, PAGE_H, dtype=np.float32)[:, None, None]
    page_f = page.astype(np.float32) * grad + noise
    return np.clip(page_f, 0.0, 255.0).astype(np.uint8)


def _draw_text_lines(page: np.ndarray, n_lines: int = 9) -> None:
    """在合成页上画多条水平印刷文字行（OpenCV Hershey 字体，确定性）。"""
    margin_x = 55
    top_y = 140
    line_gap = 85
    for i in range(n_lines):
        text = f"{i + 1}. {TEXT_LINES[i % len(TEXT_LINES)]}"
        cv2.putText(
            page,
            text,
            (margin_x, top_y + i * line_gap),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )


def synth_fold_crease(seed: int = SEED) -> np.ndarray:
    """折叠/折痕页：竖直折痕右半页纵向错位 + 暗带阴影与高光折线。"""
    rng = np.random.default_rng(seed)
    page = _blank_page(rng, base=245)
    _draw_text_lines(page, n_lines=9)
    h, w = page.shape[:2]
    fold_x = int(w * 0.53)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx.copy()
    map_y = yy.copy()
    shift_px = 24.0
    right = xx >= fold_x
    map_y[right] = yy[right] + shift_px
    folded = cv2.remap(
        page,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    xs = np.arange(w, dtype=np.float32)
    dist = np.abs(xs - fold_x)
    shade = 0.55 + 0.45 * np.clip(dist / 26.0, 0.0, 1.0)
    folded = np.clip(folded.astype(np.float32) * shade[None, :, None], 0.0, 255.0)
    folded = folded.astype(np.uint8)
    line_x = fold_x + 2
    if 0 <= line_x < w:
        folded[:, line_x] = np.clip(
            folded[:, line_x].astype(np.int16) + 35, 0, 255
        ).astype(np.uint8)
    return folded


def synth_severe_occlusion(seed: int = SEED + 1) -> np.ndarray:
    """严重遮挡：大块黑色矩形遮住第 2–9 行文字，只留顶部一行完整文字。"""
    rng = np.random.default_rng(seed)
    page = _blank_page(rng, base=246)
    _draw_text_lines(page, n_lines=9)
    h, w = page.shape[:2]
    x0, x1 = int(w * 0.12), int(w * 0.88)
    y0, y1 = int(h * 0.17), int(h * 0.86)
    page[y0:y1, x0:x1] = (10, 10, 10)
    return page


def synth_insufficient_texture(seed: int = SEED + 2) -> np.ndarray:
    """纹理不足：近乎空白页，只有轻微梯度/噪声和一个很淡的短词。"""
    rng = np.random.default_rng(seed)
    page = _blank_page(rng, base=247)
    h, w = page.shape[:2]
    cv2.putText(
        page,
        "draft",
        (int(w * 0.10), int(h * 0.18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (165, 165, 165),
        1,
        cv2.LINE_AA,
    )
    return page


def build_failure_cases() -> list[dict]:
    return [
        {
            "id": "fold_crease",
            "failure_type": "折叠/折痕",
            "seed": SEED,
            "description": (
                "高 1000 × 宽 800 的合成文字页（9 行印刷文字），沿 x≈53% 处竖直折痕，"
                "右半页相对左半页纵向错位 24px，折痕附近叠加暗带阴影与高光折线。"
            ),
            "image": synth_fold_crease(SEED),
        },
        {
            "id": "severe_occlusion",
            "failure_type": "严重遮挡",
            "seed": SEED + 1,
            "description": (
                "高 1000 × 宽 800 的合成文字页（9 行印刷文字），中央覆盖近黑色大矩形"
                "（x 12%–88%，y 17%–86%），遮住第 2–9 行文字，只留顶部 1 行完整文字。"
            ),
            "image": synth_severe_occlusion(SEED + 1),
        },
        {
            "id": "insufficient_texture",
            "failure_type": "纹理不足",
            "seed": SEED + 2,
            "description": (
                "高 1000 × 宽 800 的近乎空白合成纸面：轻微亮度梯度 + 固定种子噪声，"
                "只有一个很淡的短词，缺少可检测的文字行纹理。"
            ),
            "image": synth_insufficient_texture(SEED + 2),
        },
    ]


def run_failure_cases(out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    display = {"traditional": "Traditional", "model": "UVDoc model"}
    for case in build_failure_cases():
        image = case["image"]
        h, w = image.shape[:2]
        _write_png(out_dir / f"failure_{case['id']}_input.png", image)
        panels = [("Input", _resize_to_height(image, 640))]
        for method in ("traditional", "model"):
            result, summary = _call_dewarp(image, method)
            row = {
                "case": case["id"],
                "failure_type": case["failure_type"],
                "description": case["description"],
                "seed": case["seed"],
                "image_shape": [h, w, 3],
                "method": method,
                **summary,
            }
            rows.append(row)
            panel = _panel_for_result(
                result, summary, display[method], (h, w)
            )
            panels.append((display[method], _resize_to_height(panel, 640)))
            if result is not None and result.success and result.image is not None:
                _write_png(
                    out_dir / f"failure_{case['id']}_{method}.png", result.image
                )
            status = "成功" if summary["success"] else "失败"
            print(
                f"[failure] {case['id']} / {method}: {status} "
                f"({summary['elapsed_ms']:.0f} ms) {summary['message']}"
            )
        strip = draw_result_strip(
            panels,
            padding=10,
            bg=(245, 245, 245),
            font_scale=0.9,
            thickness=2,
        )
        _write_png(out_dir / f"failure_{case['id']}_compare.png", strip)
    return rows


# ------------------------------------------------------------------ 结果落盘（json / md）


def write_failure_json(rows: list[dict], path: Path) -> None:
    payload = {
        "generated_by": "experiments/dewarp/run_visualize.py",
        "seed": SEED,
        "elapsed_unit": "ms",
        "model_weights_present": bool(MODEL_PATH.is_file()),
        "methods": ["traditional", "model"],
        "note": (
            "合成失败案例由固定种子确定性生成，输入与对比图保存在 "
            "experiments/dewarp/out_viz/（PNG 已被 .gitignore 忽略）；"
            "success / message / elapsed_ms 均为本次实测结果。"
        ),
        "rows": [_jsonable(row) for row in rows],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_failure_md(rows: list[dict], path: Path) -> None:
    lines = [
        "# 展平失败案例记录",
        "",
        (
            f"本文件由 `experiments/dewarp/run_visualize.py` 自动生成；合成案例固定随机种子 "
            f"`SEED = {SEED}`，在脚本内确定性生成，不向 `data/` 提交图片。输入与对比图保存在 "
            "`experiments/dewarp/out_viz/`，该目录下的 PNG 已被 `.gitignore` 忽略。"
        ),
        "",
        "## 结果总表",
        "",
        "| 案例 | 失败类型 | 方法 | success | 耗时 (ms) | message |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        msg = str(row["message"]).replace("|", "\\|").replace("\n", " ")
        ok = "True" if row["success"] else "False"
        lines.append(
            f"| `{row['case']}` | {row['failure_type']} | `{row['method']}` | {ok} | "
            f"{row['elapsed_ms']:.2f} | {msg} |"
        )

    lines += ["", "## 案例构造", ""]
    seen: list[str] = []
    for row in rows:
        if row["case"] in seen:
            continue
        seen.append(row["case"])
        h, w = row["image_shape"][:2]
        lines.append(
            f"- `{row['case']}`（{row['failure_type']}，种子 `{row['seed']}`，输入 {h}×{w}）："
            f"{row['description']}"
        )

    lines += ["", "## 各方法输出与诊断", ""]
    diag_order = (
        "detected_text_lines",
        "curve_degree",
        "max_abs_shift_px",
        "shift_clamped",
        "valid_ratio",
        "grid_warp_mean",
        "shrink",
        "model_load_ms",
    )
    for row in rows:
        status = "成功" if row["success"] else "失败"
        diag = row.get("diagnostics") or {}
        parts = [f"{key}={diag[key]}" for key in diag_order if key in diag]
        diag_text = "，".join(parts) if parts else "无"
        lines.append(
            f"- `{row['case']}` / `{row['method']}`：{status}，耗时 "
            f"{row['elapsed_ms']:.2f} ms（墙钟 {row['wall_ms']:.2f} ms），message："
            f"`{row['message']}`；诊断：{diag_text}"
        )

    lines += [
        "",
        "## 如何解读",
        "",
        (
            "- `success=True` 只表示算法返回了满足契约的图像/网格，不等于视觉上展平正确："
            "传统方法在检测到足够文字行时仍可能拟合到折痕/遮挡造成的异常基线；"
            "UVDoc 在内容稀少时也会输出网格（除非权重、依赖或推理出错）。"
        ),
        "- `success=False` 时 `image` 为 `None`，message 给出拒识原因，没有伪造输出。",
        (
            "- 耗时列是 `DewarpResult.elapsed_ms`，墙钟时间包含调用开销，均按实测记录；"
            "模型首次调用包含 onnxruntime 会话加载，后续复用缓存。"
        ),
        (
            "- 合成案例的输入与对比图保存在 `experiments/dewarp/out_viz/`，"
            "文件名以 `failure_` 开头。"
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ 入口


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[viz] 输出目录: {OUT_DIR}")
    raw_rows = run_raw_visualizations(OUT_DIR)
    print(f"[viz] data/raw 处理完成: {len(raw_rows)} 张")

    failure_rows = run_failure_cases(OUT_DIR)
    write_failure_json(failure_rows, FAILURE_JSON)
    write_failure_md(failure_rows, FAILURE_MD)
    print(f"[failure] 已写入: {FAILURE_JSON}")
    print(f"[failure] 已写入: {FAILURE_MD}")


if __name__ == "__main__":
    main()
