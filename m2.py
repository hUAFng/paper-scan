
# V0 全局 Otsu	cv2.threshold(middle, 0, 255, THRESH_BINARY_INV + THRESH_OTSU)，对整个图算一个阈值
# V1 背景除法	先 flat = gray / bg * 255，再对 flat 求 Otsu		
# V2 局部阈值（本地阈值）	ink_mask(middle, bg, radius=8, offset=10)	


import numpy as np
import cv2

import time
import argparse, sys
from pathlib import Path

from m0_task import (PROJECT_ROOT, default_params, load_image, to_gray,
                     resize_to_width, run_dir_for, save_outputs,_write_image)



# 抹平内容，返回背景
def estimate_background(gray, radius=8):
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), radius,
                      borderType=cv2.BORDER_REFLECT)
    return bg

# 返回墨水区域(内容)
def ink_mask(gray, bg, offset=10, polarity="dark"):
    diff = (bg - gray) if polarity == 'dark' else (gray - bg)
    return ((diff>offset)*255).astype(np.uint8)

# 返回亮度统计
def illumination_stats(bg):
    values = bg.ravel()  # to 1D
    p1,p5,p50,p95,p99 = np.percentile(values, [1,5,50,95,99])
    return {
        "p1": float(p1), "p5": float(p5), "p50": float(p50),
        "p95": float(p95), "p99": float(p99),
        "depth": float(p5 / max(p50, 1e-6)),
        "spread": float(p95 / max(p5, 1e-6)), 
    }

# 返回墨水区域统计
def region_ink_ratio(mask, bg, low_q=20, high_q=80):
    p_low,p_high = np.percentile(bg,[low_q,high_q])
    dark = bg <= p_low  # 纸张暗区
    bright = bg >= p_high  # 纸张亮区
    dark_mean = float((mask[dark]>0).mean())  # 计算暗区墨水覆盖率
    bright_mean = float((mask[bright]>0).mean()) # 计算亮区墨水覆盖率

    # 正确来说  暗区的墨水覆盖率应约等于亮区的墨水覆盖率
    return {
        "dark": dark_mean, "bright": bright_mean,
        "ratio": dark_mean / max(bright_mean, 1e-6),
        "n_dark": int(dark.sum()), "n_bright": int(bright.sum()),
    }

# 对画面的各块进行统计
def stroke_stats(mask,min_area=5):
    mask = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.nonzero(st[1:, cv2.CC_STAT_AREA] >= min_area)[0] + 1

    clean = np.isin(lab, keep).astype(np.uint8)
    area = st[keep, cv2.CC_STAT_AREA]
    dt = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    w = dt[clean > 0] * 2
    return {
        "n_components": int(len(keep)),
        "area_median": float(np.median(area)) if len(area) else 0.0,
        "width_median": float(np.median(w)) if len(w) else 0.0,
        "width_p90": float(np.percentile(w, 90)) if len(w) else 0.0,
        "ink_frac": float(clean.mean()),
    }


def compare_masks(a, b):
    a = (a > 0)
    b = (b > 0)
    inter = np.logical_and(a, b).sum()
    return {
        "iou": float(inter / max(np.logical_or(a, b).sum(), 1)),
        "recall": float(inter / max(a.sum(), 1)),
        "precision": float(inter / max(b.sum(), 1)),
        "ink_a": float(a.mean()),
        "ink_b": float(b.mean()),
    }


def _require_mask_arg(ap, path, shape, name):
    if not path.exists():
        ap.error(f"{name} not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        ap.error(f"{name} cannot decode: {path}")
    if img.shape != shape:
        ap.error(f"{name} shape {img.shape} != mask {shape}")
    uniq = np.unique(img)
    if uniq.size > 2 or uniq.max() < 128:
        ap.error(f"{name} is not a binary mask (255=ink), got {uniq.size} levels, "
                 f"max={int(img.max())}; pass a mask_*.png / result.png, not a gray photo")


def relight_divide(gray, bg):
    flat = np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255)
    return flat.astype(np.uint8)

def main(argv=None):
    ap = argparse.ArgumentParser(description="M2：阴影纸面 → 局部阈值 → 笔画核验")
    ap.add_argument("image", type=Path, help="M1 产物 runs/v1/<stem>/result.png")
    ap.add_argument("--radius", type=float, default=8)
    ap.add_argument("--offset", type=float, default=10)
    ap.add_argument("--polarity", default="dark", choices=["dark", "light"])
    ap.add_argument("--min-area", type=int, default=5)
    ap.add_argument("--ref", type=Path, default=None, help="参考 mask（255=墨）")
    ap.add_argument("--version", default="m2")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    origin = load_image(args.image)
    middle = to_gray(origin)
    if middle.shape[1] > 1200:
        middle = resize_to_width(middle, 1200)

    bg = estimate_background(middle, args.radius)

    # way A
    mask = ink_mask(middle, bg, args.offset, args.polarity)

    # way B  全局阈值法 
    flat = relight_divide(middle, bg)
    _, otsu = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, v0 = cv2.threshold(middle, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    proc_ms = (time.perf_counter() - t0) * 1000.0

    stats = {
        "illumination": illumination_stats(bg),
        "region":       region_ink_ratio(mask, bg),
        "stroke_local": stroke_stats(mask, args.min_area),
        "stroke_otsu":  stroke_stats(otsu, args.min_area),
        "stroke_v0":    stroke_stats(v0, args.min_area),
        "radius": args.radius, "offset": args.offset,
        "polarity": args.polarity, "min_area": args.min_area,
        "version": args.version,
        "steps": ["estimate_background", "ink_mask", "relight_divide", "otsu", "stats"],
    }
    if args.ref:
        _require_mask_arg(ap, args.ref, mask.shape, "--ref")
        ref = cv2.imread(str(args.ref), cv2.IMREAD_GRAYSCALE)
        stats["compare"] = compare_masks(mask, ref)

    stem = args.image.parent.name if args.image.stem == "result" else args.image.stem
    run_dir = run_dir_for(args.version, stem)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_outputs(run_dir, origin, middle, mask, stats, args.image, proc_ms)
    _write_image(run_dir / "bg.png", np.clip(bg, 0, 255).astype(np.uint8))
    _write_image(run_dir / "flat.png", flat)
    _write_image(run_dir / "mask_v0.png", v0)
    _write_image(run_dir / "mask_v1.png", otsu)
    _write_image(run_dir / "mask_v2.png", mask)
    print(f"[{args.version}] {args.image.name} {middle.shape[1]}x{middle.shape[0]} "
      f"ink={stats['stroke_local']['ink_frac']:.4f} "
      f"wi={stats['stroke_local']['width_median']:.2f}/"
      f"{stats['stroke_otsu']['width_median']:.2f} proc_ms={proc_ms:.1f} -> {run_dir}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())