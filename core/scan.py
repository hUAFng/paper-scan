
import cv2
import numpy as np
from pathlib import Path

"""width 指的是缩放后的横边限度点"""
def load_and_resize(path, width=800): 
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    buf = np.fromfile(path,dtype=np.uint8)
    img = cv2.imdecode(buf,cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("File exists but cannot decode image")
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    if width <= 0:
        raise ValueError(f"target_width must be positive, got {width}")
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    h,w = img.shape[:2]
    long_edge = max(h,w)
    if long_edge <= width:
        return gray
    scale = width / long_edge
    new_w = max(1,round(w*scale))
    new_h = max(1,round(h*scale))
    return cv2.resize(gray,(new_w,new_h),interpolation=cv2.INTER_AREA)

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


def _to_pixels(quad,w,h):
    q = np.array(quad,dtype=np.float32).reshape(4,2)
    if q.min() < 0.0 or q.max() > 1.0:
        raise ValueError( f"corners must be normalized to [0,1], got min={q.min():.3f} max={q.max():.3f}")
    return q*np.float32([w,h])

def _pick_corners(img,n=4):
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
def warp(gray, quad,out_long=None,return_h=False):    
    """out_long:输出长边的像素长"""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expect (H,W) uint8 gray, got shape={gray.shape} dtype={gray.dtype}")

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


DELIVER_LONG = 1600 # 交付图统一长边：跨图只有同尺寸才能逐像素比指标

REF_LONG = 618 # sigma 标定基准：长边为 618 px 时 radius 就等于像素 sigma

# radius 随尺寸换算
def _sigma(gray,radius,ref_long=REF_LONG):
    return radius* max(gray.shape[:2]) / ref_long

def _estimate_background(gray,radius=8):
    bg = cv2.GaussianBlur(gray.astype(np.float32),(0,0),radius,
                         borderType=cv2.BORDER_REFLECT)
    return bg

# 亮度重映射 = 灰度值/背景亮度*255
def _relight_divide(gray,bg):
    p = np.percentile(bg, 95)    # 选择95分位，保留光照层次
    flat = np.clip(gray.astype(np.float32)/np.maximum(bg,1.0)*p,0,255)
    return flat.astype(np.uint8)

def _whiten(flat, q=80):
    w = float(np.percentile(flat, q))
    return np.clip(flat.astype(np.float32) / max(w, 1) * 255, 0, 255).astype(np.uint8)

# 将中间层灰层的差异再次拉开 线性变换
def _stretch_contrast(flat,low=0.5,high=99.5):
    lo = np.percentile(flat,low)
    hi = np.percentile(flat,high)
    out = np.clip((flat.astype(np.float32)-lo)/max((hi-lo),1)*255,0,255)
    return out.astype(np.uint8)

def _to_bw(flat,radius=25,offset=25,ref_long=REF_LONG):
    if flat.ndim != 2:
        raise ValueError(f"expect (H,W) gray,got {flat.shape}")
    g = np.clip(np.asarray(flat,dtype=np.float32),0,255)
    bg = _estimate_background(g,_sigma(g, radius, ref_long))
    return (((bg-g)>offset)*255).astype(np.uint8)

def enhance(gray, mode="gray", radius=50,ref_long=REF_LONG):                    
    if gray.ndim != 2:
        raise ValueError(f"expect (H,W) gray, got {gray.shape}")
    if mode not in ("gray", "bw"):
        raise ValueError(f"mode must be gray|bw, got {mode}")

    bg = _estimate_background(gray, _sigma(gray, radius, ref_long))
    flat = _relight_divide(gray, bg)         
    flat = _whiten(flat)             #  纸推到白，uint8
    flat = _stretch_contrast(flat)           

    if mode == "bw":
        return 255 - _to_bw(flat)            
    return flat

# 中值滤波
def denoise(gray, k=3):
    if k < 3 or k % 2 == 0:
        raise ValueError(f"denoise: k must be odd and >= 3, got {k}")
    return cv2.medianBlur(gray, k)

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

def run_pipeline(path, corners=None, width=1440,out_long=None):
    """corners 为归一化坐标 [0,1]；out_long 为输出长边，交付图统一传 DELIVER_LONG。
    out_long=None 表示不重采样（原生尺寸），只用于预览。"""
    gray = load_and_resize(path, width)

    if corners is not None:
        quad = _to_pixels(corners,gray.shape[1],gray.shape[0])
    else:
        quad = _pick_corners(gray)
    gray = warp(gray, quad,out_long)
    gray = enhance(gray)
    gray = denoise(gray)
    return gray


