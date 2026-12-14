"""基线回归：把 data/raw 里每张图跑一遍，记录「真实结果」而不是印象。

三件事一次做完（对应 PROJECT_PLAN §10 第 2、3 条）：

  1. 旧方法 detect_quad(gray) 与 新原型 detect_page(bgr) 各自的结果与 IoU，
     两套并列保留，并在表里标明用的是哪一套。
  2. 固定参数流水线 scan_one() 是否跑通、耗时多少。
  3. 输出图的四个代理指标（锐度/白度/对比/直线度），供改之前 vs 改之后对照。

用法：
    py -m experiments.baseline.run_baseline            # 写 result.json + result.md
    py -m experiments.baseline.run_baseline --stdout   # 只打到终端，不落盘

产物落在本目录，进 git；它属于「有历史价值的记录」，不是临时输出。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:          # 支持 py experiments/baseline/run_baseline.py 直接跑
    sys.path.insert(0, str(ROOT))

from app import scan_one               # noqa: E402
from core import quad, scan            # noqa: E402
from evaluation import metrics as M    # noqa: E402

RAW = ROOT / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images() -> list[Path]:
    if not RAW.is_dir():
        return []
    return sorted(p for p in RAW.iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def detect_pair(path: Path, truth: np.ndarray | None, width: int) -> dict:
    """同一张图上跑两套找边，返回可序列化结果。"""
    bgr = scan.load_and_resize(path, width=width, color=True)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    row: dict = {"shape_wh": [w, h], "has_truth": truth is not None}
    # 直线度只对输入图有意义：校正后纸边已被裁掉，输出图上量它是 0 属正常。
    row["input_straightness"] = M.straightness(bgr)

    t0 = time.perf_counter()
    old = quad.detect_quad(gray)
    row["old"] = {"method": "detect_quad(gray)", "ok": old is not None,
                  "ms": round((time.perf_counter() - t0) * 1000, 1)}

    t0 = time.perf_counter()
    new = quad.detect_page(bgr) or {}
    row["new"] = {"method": "detect_page(bgr)", "ok": new.get("corners") is not None,
                  "status": new.get("status"), "score": new.get("score"),
                  "ms": round((time.perf_counter() - t0) * 1000, 1)}

    if truth is not None:
        for key, det in (("old", old), ("new", new.get("corners"))):
            if det is not None:
                row[key].update(quad.quad_metrics(det, truth, (w, h)))
    return row


def run(width: int) -> dict:
    truth_all = quad.load_truth()
    images = list_images()
    rows = []
    for path in images:
        truth = truth_all.get(path.name)
        row = {"image": path.name}
        try:
            row.update(detect_pair(path, truth, width))
        except Exception as exc:                        # 单张失败不掐断整轮
            row["detect_error"] = f"{type(exc).__name__}: {exc}"

        t0 = time.perf_counter()
        img, info = scan_one(path)
        row["pipeline"] = {
            "ok": img is not None,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "source": info.get("source"),
            "error": info.get("error"),
            "detail": info.get("error_detail"),
        }
        if img is not None:
            row["output"] = {"shape_wh": [int(img.shape[1]), int(img.shape[0])],
                             **M.all_metrics(img)}
        rows.append(row)

    return {
        "generated_by": "experiments/baseline/run_baseline.py",
        "width": width,
        "raw_dir": str(RAW),
        "count": len(rows),
        "truth_images": sorted(truth_all),
        "rows": rows,
    }


def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def to_markdown(result: dict) -> str:
    lines = [
        "# 基线结果",
        "",
        "由 `py -m experiments.baseline.run_baseline` 生成，勿手改。",
        "",
        f"- 输入目录：`{result['raw_dir']}`（{result['count']} 张）",
        f"- 加载宽度：{result['width']}",
        f"- 有真值的图：{', '.join(result['truth_images']) or '无'}",
        "",
        "## 找边：两套方法并列",
        "",
        "| 图 | 旧 detect_quad | IoU | 新 detect_page | 状态 | IoU | 面积比 | 最大误差% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        old = row.get("old", {})
        new = row.get("new", {})
        lines.append("| {img} | {o} | {oi} | {n} | {st} | {ni} | {ar} | {ep} |".format(
            img=row["image"],
            o="OK" if old.get("ok") else "--",
            oi=_fmt(old.get("iou")),
            n="OK" if new.get("ok") else "--",
            st=_fmt(new.get("status")),
            ni=_fmt(new.get("iou")),
            ar=_fmt(new.get("area_ratio")),
            ep=_fmt(new.get("err_pct_max"), 2),
        ))

    lines += [
        "",
        "## 流水线与输出指标",
        "",
        "输入直线度 = 原图上最长直线 / 对角线，越接近 1 说明纸边越完整（越容易找边）；",
        "输出指标只对校正后的交付图计算 —— 纸边已被裁掉，所以输出图不再量直线度。",
        "",
        "| 图 | 跑通 | 角点来源 | 耗时ms | 输出尺寸 | 锐度 | 白度 | 对比 | 输入直线度 | 错误 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        p = row.get("pipeline", {})
        o = row.get("output", {})
        lines.append("| {img} | {ok} | {src} | {ms} | {size} | {sh} | {wh} | {ct} | {st} | {err} |".format(
            img=row["image"],
            ok="OK" if p.get("ok") else "--",
            src=_fmt(p.get("source")),
            ms=_fmt(p.get("ms")),
            size="×".join(str(x) for x in o.get("shape_wh", [])) or "-",
            sh=_fmt(o.get("sharpness"), 1),
            wh=_fmt(o.get("whiteness"), 1),
            ct=_fmt(o.get("contrast"), 1),
            st=_fmt(row.get("input_straightness"), 3),
            err=_fmt(p.get("detail")) if not p.get("ok") else "-",
        ))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    # Windows 控制台默认 GBK，表格里的中文与符号会直接抛 UnicodeEncodeError。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):        # 非 TTY 或被重定向时 reconfigure 可能不可用
        pass

    ap = argparse.ArgumentParser(description="六图基线回归")
    ap.add_argument("--width", type=int, default=1440, help="加载宽度，默认 1440（与 evaluate 一致）")
    ap.add_argument("--stdout", action="store_true", help="只打印，不写文件")
    args = ap.parse_args(argv)

    result = run(args.width)
    if not result["count"]:
        print(f"没找到图片：{RAW}", file=sys.stderr)
        return 1

    md = to_markdown(result)
    if args.stdout:
        print(md)
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "result.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"已写入 {OUT_DIR / 'result.json'} 与 {OUT_DIR / 'result.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
