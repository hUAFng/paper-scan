"""UVDoc 网格版：模型只输出 45x31 的坐标网格，再对原分辨率图做 remap。

这才是论文原本的接法：网格与分辨率无关，采样作用在原图上，细节不损失。
对比「图像版 ONNX」——它输出一张 488x712 的成品图，放大回原尺寸必然发软。

用法：

    .venv\\Scripts\\python.exe experiments\\uvdoc\\run_grid.py
    .venv\\Scripts\\python.exe experiments\\uvdoc\\run_grid.py data\\raw\\2_pair_lite.jpg

产物：experiments/uvdoc/out_grid/<原名>_[B|D].png 与 result_grid.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out_grid"
MODEL = ROOT / "models" / "uvdoc-grid" / "UVDoc_grid.onnx"

sys.path.insert(0, str(ROOT))
from app import scan_one  # noqa: E402

# 网格版固定输入：高 720、宽 496（与图像版 712x488 不同，别混用）
IN_H, IN_W = 720, 496


def predict_grid(sess: ort.InferenceSession, bgr: np.ndarray) -> np.ndarray:
    """只跑模型，拿回 45x31 的归一化坐标网格。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp = cv2.resize(rgb, (IN_W, IN_H)).astype(np.float32) / 255
    name = sess.get_inputs()[0].name
    grid = sess.run(None, {name: inp.transpose(2, 0, 1)[None]})[0]
    return np.transpose(grid[0], (1, 2, 0))  # (45, 31, 2)


def remap_by_grid(bgr: np.ndarray, grid_2d: np.ndarray, shrink: float = 1.0) -> np.ndarray:
    """把 45x31 网格双线性放大到原图尺寸，再对原图采样。

    shrink > 1 会把纸面在画面里缩小一点：模型总把内容铺满画框，
    乘一下能把被推到框外的四边内容拉回来，代价是四周出现拉伸的边。
    """
    h, w = bgr.shape[:2]
    g = cv2.resize(grid_2d, (w, h), interpolation=cv2.INTER_LINEAR)
    map_x = (((g[..., 0] * shrink) + 1) / 2) * (w - 1)
    map_y = (((g[..., 1] * shrink) + 1) / 2) * (h - 1)
    return cv2.remap(
        bgr,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def pad_white(bgr: np.ndarray, ratio: float) -> tuple[np.ndarray, int, int]:
    """四周补白边，避免展平时把纸的边推到画框外被裁掉。"""
    h, w = bgr.shape[:2]
    py, px = int(round(h * ratio)), int(round(w * ratio))
    padded = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return padded, py, px


def crop_padding(bgr: np.ndarray, py: int, px: int) -> np.ndarray:
    """把补的白边按同样比例裁回去，剩下纸面本身。"""
    h, w = bgr.shape[:2]
    return bgr[py : h - py, px : w - px]


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not MODEL.exists():
        print(f"权重不存在: {MODEL}")
        return 1

    paths = [Path(p) for p in argv[1:]] or sorted(RAW_DIR.glob("*.jpg"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    print(f"输入名 {sess.get_inputs()[0].name} | 网格版输入 {IN_W}x{IN_H} | {len(paths)} 张\n")

    rows = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"{path.name:32s} 读不出来，跳过")
            continue

        # A：现有流程（找边 + 透视校正 + 增强），作为基线
        t0 = time.perf_counter()
        flat_a, info = scan_one(str(path))
        sec_a = time.perf_counter() - t0
        if flat_a is None:
            print(f"{path.name:32s} 找边失败: {info.get('error')}")
            continue
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_A_traditional.png"), flat_a)

        # B：A 的结果交给 UVDoc 网格版展平
        t0 = time.perf_counter()
        grid_b = predict_grid(sess, flat_a)
        flat_b = remap_by_grid(flat_a, grid_b)
        sec_b = time.perf_counter() - t0
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_B_grid.png"), flat_b)

        # D：错误用法——原图（含桌面）直接展平
        t0 = time.perf_counter()
        grid_d = predict_grid(sess, bgr)
        flat_d = remap_by_grid(bgr, grid_d)
        sec_d = time.perf_counter() - t0
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_D_grid_raw.png"), flat_d)

        # E：B 的改进版——网格整体外扩 12%，把被推到画框外的四边拉回来
        t0 = time.perf_counter()
        flat_e = remap_by_grid(flat_a, predict_grid(sess, flat_a), shrink=1.12)
        sec_e = time.perf_counter() - t0
        cv2.imwrite(str(OUT_DIR / f"{path.stem}_E_grid_padded.png"), flat_e)

        # 网格形变量：与恒等映射的偏差，能说明模型到底改了多少
        ident = np.stack(
            np.meshgrid(
                np.linspace(-1, 1, grid_b.shape[1], dtype=np.float32),
                np.linspace(-1, 1, grid_b.shape[0], dtype=np.float32),
            ),
            axis=-1,
        )
        warp = float(np.abs(grid_b - ident).mean())

        rows.append({
            "file": path.name,
            "A_seconds": round(sec_a, 2),
            "B_seconds": round(sec_b, 2),
            "D_seconds": round(sec_d, 2),
            "E_seconds": round(sec_e, 2),
            "grid_warp_mean": round(warp, 4),
            "out_size": list(flat_b.shape[:2][::-1]),
        })
        print(f"{path.name:32s} A {sec_a:5.2f}s  B {sec_b:5.2f}s  D {sec_d:5.2f}s  "
              f"E {sec_e:5.2f}s  网格平均偏移 {warp:.4f}  出图 {flat_b.shape[1]}x{flat_b.shape[0]}")

    if rows:
        print("\n合计：A=%.2f 秒（传统基线）  B=%.2f  D=%.2f  E=%.2f"
              % (sum(r["A_seconds"] for r in rows), sum(r["B_seconds"] for r in rows),
                 sum(r["D_seconds"] for r in rows), sum(r["E_seconds"] for r in rows)))

    (HERE / "result_grid.json").write_text(
        json.dumps({"runtime": f"onnxruntime {ort.__version__}", "runs": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果写入 {(HERE / 'result_grid.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
