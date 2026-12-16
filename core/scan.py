
import cv2
import numpy as np
from pathlib import Path
import sys
import time
import argparse
import hashlib
import json

try:                                  
    from .const import (DELIVER_LONG, COLOR_GAMMA, REF_LONG,
                        LOCAL_WHITE_BLOCKS, LOCAL_WHITE_Q,
                        CONTRAST_GAMMA, SHARP_SIGMA, SHARP_AMOUNT)
except ImportError:          
    from const import (DELIVER_LONG, COLOR_GAMMA, REF_LONG,
                       LOCAL_WHITE_BLOCKS, LOCAL_WHITE_Q,
                       CONTRAST_GAMMA, SHARP_SIGMA, SHARP_AMOUNT)


class PipelineFailure(Exception):
    """流水线的可选阶段失败：reason 写入 info['error']，detail 给人看。"""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def load_and_resize(path, width=800, color=False):
    """width 指的是缩放后的横边限度点"""
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    buf = np.fromfile(path,dtype=np.uint8)
    img = cv2.imdecode(buf,cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("File exists but cannot decode image")
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")

    if not color:
        img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    h,w = img.shape[:2]
    long_edge = max(h,w)
    if long_edge <= width:
        return img
    scale = width / long_edge
    return cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)


# 顺时针排序四个点位
def _order_corners(pts):
    p = np.asarray(pts,dtype=np.float32).reshape(4,2)
    order = np.lexsort((p[:,0],p[:,1]))
    top, bot = p[order[:2]], p[order[2:]]
    top = top[np.argsort(top[:, 0], kind="stable")]
    bot = bot[np.argsort(bot[:, 0], kind="stable")]
    return np.stack([top[0], top[1], bot[1], bot[0]]).astype(np.float32)

def _target_size(quad):
    w = max(np.hypot(*(quad[1] - quad[0])), np.hypot(*(quad[2] - quad[3])))
    h = max(np.hypot(*(quad[3] - quad[0])), np.hypot(*(quad[2] - quad[1])))
    return max(round(float(w)), 1), max(round(float(h)), 1)


def _to_pixels(quad, w, h):
    q = np.array(quad,dtype=np.float32).reshape(4,2)
    if q.min() < 0.0 or q.max() > 1.0:
        raise ValueError( f"corners must be normalized to [0,1], got min={q.min():.3f} max={q.max():.3f}")
    return q*np.float32([w,h])

def _pick_corners(img, n=4):
    pts = []
    base = cv2.cvtColor(img,cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    vis = base.copy()
    win = "pick corners"

    def __redraw():
        vis[:] = base
        for i, (px, py) in enumerate(pts, 1):
            cv2.circle(vis, (px, py), 6, (0, 0, 255), 2)
            cv2.putText(vis, str(i), (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    def __on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))
            __redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()
            __redraw()
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, __on_mouse)
    __redraw()
    while True:
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if len(pts) >= n or k in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    return pts


# 输入的尺寸会改变，这里需要固定透视变换输出的尺寸，便于enhance处理
def warp(gray, quad, out_long=None, return_h=False):
    """out_long:输出长边的像素长"""
    if gray.ndim not in (2, 3) or gray.dtype != np.uint8:
        raise ValueError(f"expect (H,W) or (H,W,3) uint8, got shape={gray.shape} dtype={gray.dtype}")
    if gray.ndim == 3 and gray.shape[2] != 3:
        raise ValueError(f"expect 3 channels, got shape={gray.shape}")

    src = _order_corners(quad)
    w,h = _target_size(src)
    if out_long is not None:
        if out_long < 2:
            raise ValueError(f"out_long must be >= 2, got {out_long}")
        s = out_long / max(w,h)
        w,h=max(round(w*s),1),max(round(h*s),1)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    H = cv2.getPerspectiveTransform(src,dst)
    if H is None or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError(f"degenerate quad: {src.tolist()}")

    warped = cv2.warpPerspective(
        gray,H,(w,h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )
    return (warped, H) if return_h else warped




# radius 随尺寸换算
def _sigma(gray, radius, ref_long=REF_LONG):
    return radius* max(gray.shape[:2]) / ref_long

def _estimate_background(gray, radius=8):
    bg = cv2.GaussianBlur(gray.astype(np.float32),(0,0),radius,
                         borderType=cv2.BORDER_REFLECT)
    return bg

# 亮度重映射 = 灰度值/背景亮度*255
def _relight_divide(gray, bg):
    p = np.percentile(bg, 95)    # 选择95分位，保留光照层次
    flat = np.clip(gray.astype(np.float32)/np.maximum(bg,1.0)*p,0,255)
    return flat.astype(np.uint8)

def _whiten(flat, q=80):
    w = float(np.percentile(flat, q))
    return np.clip(flat.astype(np.float32) / max(w, 1) * 255, 0, 255).astype(np.uint8)

# 将中间层灰层的差异再次拉开 线性变换
def _stretch_contrast(flat, low=0.5, high=99.5):
    lo = np.percentile(flat,low)
    hi = np.percentile(flat,high)
    out = np.clip((flat.astype(np.float32)-lo)/max((hi-lo),1)*255,0,255)
    return out.astype(np.uint8)

def _to_bw(flat, radius=25, offset=25, ref_long=REF_LONG):
    if flat.ndim != 2:
        raise ValueError(f"expect (H,W) gray,got {flat.shape}")
    g = np.clip(np.asarray(flat,dtype=np.float32),0,255)
    bg = _estimate_background(g,_sigma(g, radius, ref_long))
    return (((bg-g)>offset)*255).astype(np.uint8)


# 局部白场：分块取高分位 → 中值平滑 → 双三次上采样成平滑白场，再相除。
# 全局 _whiten 只能整体抬亮度，压不住横穿整页的阴影梯度（实测分块极差 23.7 灰阶）。
def _local_white(flat, blocks=LOCAL_WHITE_BLOCKS, q=LOCAL_WHITE_Q):
    h, w = flat.shape
    bh, bw = max(h // blocks, 8), max(w // blocks, 8)
    ys = range(0, h - bh + 1, bh)
    xs = range(0, w - bw + 1, bw)
    grid = np.array([[np.percentile(flat[y:y + bh, x:x + bw], q)
                      for x in xs] for y in ys], np.float32)
    if min(grid.shape) >= 3:
        grid = cv2.medianBlur(grid, 3)
    field = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(flat.astype(np.float32) / np.maximum(field, 1.0) * 255.0, 0, 255)

# gamma 压黑：255 仍映射到 255，只压中间调。
# 用 _stretch_contrast 压白会让纸从 255 掉到 206 发灰，且把笔画吃掉（实测墨 p1 从 33 掉到 0）。
def _gamma_black(img, gamma=CONTRAST_GAMMA):
    return 255.0 * np.power(np.clip(img, 0, 255) / 255.0, gamma)

# unsharp mask：上采样必然把边缘拉宽，这一步把高频补回来（手机扫描的"硬"观感主要来自它）
def _unsharp(img, sigma=SHARP_SIGMA, amount=SHARP_AMOUNT):
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigma)
    return np.clip(f * (1.0 + amount) - amount * blur, 0, 255)


# 增强对比度（灰图）
def enhance(gray, mode="gray", radius=50, ref_long=REF_LONG):
    if gray.ndim != 2:
        raise ValueError(f"expect (H,W) gray, got {gray.shape}")
    if mode not in ("gray", "bw"):
        raise ValueError(f"mode must be gray|bw, got {mode}")

    bg = _estimate_background(gray, _sigma(gray, radius, ref_long))
    flat = _relight_divide(gray, bg)
    flat = _local_white(flat)                 # 局部白场：压住残余光照梯度
    flat = _gamma_black(flat)                 # 压黑：纸保持白，中间调下压
    flat = _unsharp(flat).astype(np.uint8)    # 锐化：补偿重采样造成的边缘变宽

    if mode == "bw":
        return 255 - _to_bw(flat)
    return flat

# 增强三通道图片的对比度（彩图）
def enhance_color(bgr, radius=50, gamma=COLOR_GAMMA, ref_long=REF_LONG):
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expect (H,W,3) bgr, got {bgr.shape}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = _estimate_background(gray, _sigma(gray, radius, ref_long))
    f = bgr.astype(np.float32) / np.maximum(bg, 1.0)[..., None]
    w = f * (255.0 / max(float(np.percentile(f.mean(axis=2), 80)), 1e-6))
    w = 255.0 * np.power(np.clip(w, 0, 255) / 255.0, gamma)     # ← 新增这一步
    return np.clip(w, 0, 255).astype(np.uint8)

# 中值滤波（k=0 表示跳过：中值会把 1 px 细笔画抹掉，实测锐度掉一成以上）
def denoise(gray, k=3):
    if k == 0:
        return gray
    if k < 3 or k % 2 == 0:
        raise ValueError(f"denoise: k must be 0 or an odd int >= 3, got {k}")
    return cv2.medianBlur(gray, k)

# 计算清晰度
def sharpness(gray, ref_long=640):
    h, w = gray.shape[:2]
    if max(h, w) != ref_long:
        s = ref_long / max(h, w)
        gray = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_AREA)
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge = mag > np.percentile(mag, 97)
    r = gray.astype(np.int16) - cv2.medianBlur(gray, 3).astype(np.int16)
    return {
        "lap_var": float(cv2.Laplacian(g, cv2.CV_32F).var()),
        "tenengrad": float((mag[edge] ** 2).mean()),
        "noise": float(r[gray > np.percentile(gray, 70)].std()),
        "paper": float(np.percentile(gray, 90)),
        # 墨取 p1：手写页墨迹只占 2.8%~7%，p3 正好压在墨/纸边界上，跨图 75~131 随密度漂移
        "ink": float(np.percentile(gray, 1)),
    }

def run_pipeline(path, corners=None, width=1440, out_long=None, mode='gray', k=3, gamma=COLOR_GAMMA,
                 auto=False, info=None, dewarp=None, dewarp_shrink=1.0):
    """corners 为归一化坐标 [0,1]；out_long 为输出长边，交付图统一传 DELIVER_LONG。
    out_long=None 表示不重采样（原生尺寸），只用于预览。
    取角优先级：corners 显式给出 > auto 自动找边 > 弹窗手点（auto=False 且无 corners）。
    dewarp=None 保持原流水线；"traditional" / "model" 在透视校正之后、增强之前展平。
    dewarp_shrink 仅透传给 method="model"（>1 外扩采样）。"""
    img = load_and_resize(path, width, color=(mode=="color") or dewarp is not None)

    detect = None
    if corners is not None:
        quad = _to_pixels(corners,img.shape[1],img.shape[0])
        source = "file"
    elif auto:
        # 惰性 import：quad.py 顶部 import scan，模块级互相导入会循环
        try:
            from .quad import detect_page
        except ImportError:
            from quad import detect_page
        # 检测必须用彩色图：edge_maps 的色度线索在灰度图上恒为 0
        bgr = img if img.ndim == 3 else load_and_resize(path, width, color=True)
        detect = detect_page(bgr)
        if detect["status"] != "ok":
            print(f"自动找边失败：候选不足 clusters={detect['clusters']} "
                  f"candidates={detect['candidates']}", file=sys.stderr)
            raise SystemExit(3)
        quad = _to_pixels(detect["corners"],img.shape[1],img.shape[0])
        source = "auto"
    else:
        quad = _pick_corners(img)
        source = "manual"

    if info is not None:
        info["source"] = source
        # 记下真正用掉的归一化角点：--auto 时 corners 入参是 None，
        # 只记入参会得到 "corners": null，交付图就再也复现不出来。
        if corners is not None:
            info["corners"] = np.asarray(corners, np.float32).tolist()
        elif detect is not None:
            info["corners"] = np.asarray(detect["corners"], np.float32).tolist()
        else:
            info["corners"] = (quad / np.float32([img.shape[1], img.shape[0]])).tolist()
        if detect is not None:
            info["detect"] = {key: detect[key] for key in
                              ("clusters", "candidates", "area",
                               "cov_min", "cov_avg", "score")}

    # 采样封顶：输出长边不超过纸在输入图里的真实像素。
    # 超过它只是插值造细节，实测 native 1112 的锐度比放大到 1600 更高（lap900 690 vs 526）。
    if out_long is not None:
        tw0, th0 = _target_size(quad)
        native_long = max(tw0, th0)
        if out_long > native_long:
            out_long = int(round(native_long))
        if info is not None:
            info["native_long"] = int(round(native_long))
            info["out_long"] = int(out_long)

    img = warp(img, quad,out_long)

    if dewarp is not None:
        from .dewarp.pipeline import dewarp_document

        res = dewarp_document(img, method=dewarp, shrink=dewarp_shrink)
        if info is not None:
            info["dewarp"] = {
                "method": dewarp,
                "shrink": float(dewarp_shrink),
                "success": res.success,
                "message": res.message,
                "elapsed_ms": res.elapsed_ms,
                "diagnostics": res.diagnostics,
            }
        if not res.success:
            raise PipelineFailure("dewarp", f"展平失败：{res.message}")
        img = res.image

    if mode == 'color':
        if k != 3:
            print("note: color 档不使用 --k，已忽略", file=sys.stderr)
        return enhance_color(img,gamma=gamma)
    else:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return denoise(enhance(img, mode=mode), k)

def main(argv=None):

    ap = argparse.ArgumentParser(description="scan image")
    ap.add_argument("image", type=Path)
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--out-long", type=int, default=DELIVER_LONG, dest="out_long")
    ap.add_argument("--mode", default="gray", choices=("gray", "bw", "color"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--gamma",type=float,default=COLOR_GAMMA)
    ap.add_argument("--corners", default=None, help="四角归一化坐标 JSON;缺省则弹窗手点")
    ap.add_argument("--auto", action="store_true", help="自动找四角（与 --corners 互斥）")
    args = ap.parse_args(argv)

    if args.auto and args.corners:
        print("--auto 与 --corners 互斥，只能二选一", file=sys.stderr)
        return 2

    corners = None
    if args.corners:
        p = Path(args.corners)
        try:
            corners = json.loads(p.read_text(encoding="utf-8") if p.exists() else args.corners)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--corners 既不是存在的文件也不是合法 JSON: {e}")
        if np.asarray(corners, dtype=np.float32).shape != (4, 2):
            raise SystemExit(f"--corners 需要 4 个 [x,y]，收到 {np.asarray(corners).shape}")

    info = {}
    t0 = time.perf_counter()
    img = run_pipeline(args.image,corners=corners,width=args.width,
                       out_long=args.out_long,mode=args.mode,k=args.k,gamma=args.gamma,
                       auto=args.auto, info=info)
    proc_ms = (time.perf_counter()-t0)*1000

    tag = args.mode if args.mode == "color" else f"{args.mode}_k{args.k}"
    out_dir = Path("runs") / tag / args.image.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "result.png"
    cv2.imencode(".png", img)[1].tofile(str(dst))

    md5 = hashlib.md5(img.tobytes()).hexdigest()[:12]
    meta = {
        "input": str(Path(args.image).resolve()),
        "corners": info.get("corners", corners),
        "width": args.width, "out_long": args.out_long,
        "mode": args.mode, "k": args.k if args.mode != "color" else None,
        "shape": list(img.shape), "md5": md5, "proc_ms": round(proc_ms, 1),
        "gamma": args.gamma if args.mode == "color" else None,
        "source": info.get("source"),
    }
    if "detect" in info:
        meta["detect"] = info["detect"]
    if args.mode == "color":
        meta["sharpness"] = sharpness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    elif args.mode != "bw":
        meta["sharpness"] = sharpness(img)
    else:                                # 二值图上 lap/ten 无意义，改记墨占比
        meta["ink_ratio"] = round(float((img == 0).mean()), 6)
    (out_dir / "params.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"{dst}  {img.shape}  md5={md5}  {proc_ms:.0f} ms")

if __name__ == "__main__":
    sys.exit(main())
