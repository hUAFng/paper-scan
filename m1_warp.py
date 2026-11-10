"""M1：手选四角 → 透视校正。py m1_warp.py data/raw/1_shant.jpg"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from m0_task import (PROJECT_ROOT, default_params, load_image, to_gray,
                     resize_to_width, run_dir_for, save_outputs)


# 把 4 个角点排成顺时针 [TL, TR, BR, BL]
def order_corners(pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    delta = pts[:, None, :] - pts[None, :, :]
    dist2 = (delta ** 2).sum(axis=2)
    iu = np.triu_indices(4, k=1)
    if (dist2[iu] < 1e-6).any():
        i, j = np.argwhere(np.triu(dist2 < 1e-6, k=1))[0]
        raise ValueError(f"corners {i} and {j} are too close: {pts[i].tolist()}")

    order = np.lexsort((pts[:, 0], pts[:, 1]))
    top, bot = pts[order[:2]], pts[order[2:]]
    top = top[np.argsort(top[:, 0], kind="stable")]
    bot = bot[np.argsort(bot[:, 0], kind="stable")]
    return np.stack([top[0], top[1], bot[1], bot[0]]).astype(np.float32)


def target_size(quad: np.ndarray) -> tuple[int, int]:
    w_top = float(np.hypot(*(quad[1] - quad[0])))
    w_bot = float(np.hypot(*(quad[2] - quad[3])))
    h_left = float(np.hypot(*(quad[3] - quad[0])))
    h_right = float(np.hypot(*(quad[2] - quad[1])))

    w = max(round(max(w_top, w_bot)), 1)
    h = max(round(max(h_left, h_right)), 1)
    return w, h


# 算单应 H，把纸面四边形重采样成正视矩形
def warp_from_corners(gray, quad, size) -> tuple[np.ndarray, np.ndarray]:
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expect (H,W) uint8 gray, got shape={gray.shape} dtype={gray.dtype}")
    if len(size) != 2:
        raise ValueError(f"size must be (w, h), got {size}")

    w, h = int(size[0]), int(size[1])
    if w < 1 or h < 1:
        raise ValueError(f"size must be >= (1, 1), got {(w, h)}")

    src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    H = cv2.getPerspectiveTransform(src, dst)
    if not np.isfinite(H).all():
        raise ValueError(f"degenerate quad, homography invalid: {src.tolist()}")
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError(
            f"degenerate quad (collinear/duplicate), det(H)={np.linalg.det(H):.3e}: {src.tolist()}"
        )

    warped = cv2.warpPerspective(
        gray, H, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    if warped.shape != (h, w):
        raise ValueError(f"warped shape {warped.shape} != {(h, w)}")
    return warped, H


def pick_corners(img, n=4) -> list[tuple[int, int]]:
    pts = []
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    vis = base.copy()
    win = "pick corners"

    def redraw():
        vis[:] = base
        for i, (px, py) in enumerate(pts, 1):
            cv2.circle(vis, (px, py), 6, (0, 0, 255), 2)
            cv2.putText(vis, str(i), (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()
            redraw()

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if len(pts) >= n or k in (27, ord("q")):
            break

    cv2.destroyAllWindows()
    return pts


def _parse_corners(text: str) -> list[tuple[int, int]]:
    """把 --corners 的 "x,y;x,y;x,y;x,y" 解析成点列表（保留点击顺序）。"""
    pts = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            xs, ys = chunk.split(",")
            pts.append((int(round(float(xs))), int(round(float(ys)))))
        except ValueError:
            raise ValueError(
                f"bad --corners item {chunk!r}, expect \"x,y;x,y;x,y;x,y\""
            ) from None
    return pts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M1：手选四角 → 透视校正")
    parser.add_argument("image", type=Path, help="输入图片路径")
    parser.add_argument("--version", default="v1", help="版本目录名，默认 v1")
    parser.add_argument("--width", type=int, default=800, help="中间图长边像素，默认 800")
    parser.add_argument("--corners", default=None,
                        help='直接给四点（调试/可复现），格式 "x,y;x,y;x,y;x,y"，坐标属于 middle')
    args = parser.parse_args(argv)

    origin = load_image(args.image)
    gray = to_gray(origin)
    middle = resize_to_width(gray, args.width)

    pick_ms = 0.0
    if args.corners:
        raw = _parse_corners(args.corners)
        source = "cli"
    else:
        t_pick = time.perf_counter()
        raw = pick_corners(middle, 4)
        pick_ms = (time.perf_counter() - t_pick) * 1000.0
        source = "mouse"
    if len(raw) != 4:
        raise ValueError(f"got {len(raw)} corners, need 4")

    mh, mw = middle.shape[:2]
    for i, (x, y) in enumerate(raw):
        if not (0 <= x < mw and 0 <= y < mh):
            raise ValueError(f"corner {i} {x},{y} outside middle {mw}x{mh}")

    t0 = time.perf_counter()

    corners_middle = order_corners(raw)
    size = target_size(corners_middle)
    warped, H = warp_from_corners(middle, corners_middle, size)

    scale_x = middle.shape[1] / gray.shape[1]
    scale_y = middle.shape[0] / gray.shape[0]
    if abs(scale_y - scale_x) > 1e-3:
        raise ValueError(f"non-uniform resize: x={scale_x:.6f} y={scale_y:.6f}")
    corners_origin = corners_middle / scale_x

    params = default_params(args.width)
    params.update({
        "version": args.version,
        "steps": ["load_image", "to_gray", "resize_to_width",
                  "parse_corners" if source == "cli" else "pick_corners",
                  "order_corners", "target_size", "warp_perspective"],
        "corners_source": source,
        # 已排序 TL,TR,BR,BL；middle 用 int，origin 保留小数（逐步换算必然非整）
        "corners_middle": [[int(round(float(x))), int(round(float(y)))] for x, y in corners_middle],
        "corners_origin": [[round(float(x), 2), round(float(y), 2)] for x, y in corners_origin],
        "target_size": [int(size[0]), int(size[1])],
        "scale": round(float(scale_x), 6),
        "pick_ms": round(pick_ms, 2),
        "warp_dst": "corner_center",       # 用的是 w-1 / h-1
        "interpolation": "INTER_LINEAR",
        "border_value": 255,
        "homography": [[round(float(v), 8) for v in row] for row in H],
    })

    proc_ms = (time.perf_counter() - t0) * 1000.0
    run_dir = run_dir_for(params["version"], args.image.stem)
    record = save_outputs(run_dir, origin, middle, warped, params, args.image, proc_ms)
    w, h = record["target_size"]
    print(
        f"[{record['version']}] {record['input_name']} "
        f"middle={middle.shape[1]}x{middle.shape[0]} "
        f"-> result={w}x{h} (w/h={w / h:.3f}) "
        f"corners={source} scale={record['scale']} "
        f"pick_ms={record['pick_ms']} proc_ms={record['proc_ms']} io_ms={record['io_ms']} "
        f"-> {run_dir.relative_to(PROJECT_ROOT)}"
    )
    pts_txt = ";".join(f"{x},{y}" for x, y in record["corners_middle"])
    print(f'    --corners "{pts_txt}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
