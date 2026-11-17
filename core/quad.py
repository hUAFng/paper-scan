

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
try:
    from .const import P3_SCALE, EDGE_BLUR, EDGE_P99, EDGE_BIN, HOUGH_THR, \
        SEG_MIN_LEN, SEG_MAX_GAP, CLUSTER_D_THETA, CLUSTER_D_RHO, \
        MIN_CROSS_ANGLE, CAND_MARGIN, PAGE_AREA_MIN, PAGE_AREA_MAX, \
        PAGE_ANGLE_MIN, PAGE_ANGLE_MAX, SIDE_TOL_DEG, SIDE_TOL_RHO, SIDE_COV_MIN
    from . import scan
except ImportError:
    from const import P3_SCALE, EDGE_BLUR, EDGE_P99, EDGE_BIN, HOUGH_THR, \
        SEG_MIN_LEN, SEG_MAX_GAP, CLUSTER_D_THETA, CLUSTER_D_RHO, \
        MIN_CROSS_ANGLE, CAND_MARGIN, PAGE_AREA_MIN, PAGE_AREA_MAX, \
        PAGE_ANGLE_MIN, PAGE_ANGLE_MAX, SIDE_TOL_DEG, SIDE_TOL_RHO, SIDE_COV_MIN
    import scan

ROOT = Path(__file__).resolve().parent
TRUTH_PATH = ROOT / "eval" / "truth_corners.json"
RAW_DIR = ROOT.parent / "data" / "raw"       # data/raw 在仓库根，不在 core/ 下

# 尺子只认这四张纸面图：同一张手写 A4 在不同光照/倾角下的照片。
# 3_synth_*、2_pair_*.png 之类是实验过程产物，不该参与真值评测。
PAPER_IMAGES = ("1_shant.jpg", "1_grid.jpg", "1_shadow.jpg", "1_shant_avg_light.jpg")


# 加载四个点归一化坐标
def load_truth(path=TRUTH_PATH):
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    truth = {}
    for name,pts in raw.items():
        if name.startswith('_'):
            continue
        q = np.asarray(pts,dtype=np.float32).reshape(4,2)
        if not np.isfinite(q).all() or q.min() < 0.0 or q.max() > 1.0:
            raise ValueError(
                f"{name}: corners must be in [0,1], got min={q.min():.4f} max={q.max():.4f}"
            )
        truth[name] = q
    return truth

# 存储四个正确点的坐标（归一化）
def save_truth(truth, path=TRUTH_PATH):
    path = Path(path)
    keep = {}
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        keep = {k:v for k,v in old.items() if k.startswith('_')}
    body = {}
    for name,pts in truth.items():
        q = np.asarray(pts,dtype=np.float32).reshape(4,2)
        body[name] = [[round(float(x),4)+0.0 for x in row] for row in q]

    # 一个点占一行、四个点排成一行，比 json.dumps(indent=2) 好读得多，
    # 也让 git diff 里"哪个角动了"一眼可见。
    def num(v):
        s = f"{float(v):.4f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    merged = {**keep, **body}
    lines = ["{"]
    keys = sorted(merged)
    for i, name in enumerate(keys):
        if name.startswith("_"):
            val = json.dumps(merged[name], ensure_ascii=False)
        else:
            val = "[" + ",".join(
                "[" + ",".join(num(v) for v in row) + "]" for row in merged[name]
            ) + "]"
        tail = "," if i < len(keys) - 1 else ""
        lines.append(f'  {json.dumps(name, ensure_ascii=False)}: {val}{tail}')
    lines.append("}")
    out = "\n".join(lines) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    tmp.replace(path)



def mark_truth(names, path=TRUTH_PATH, force=False):
    truth = load_truth(path)
    for name in names:
        if name in truth and not force:
            print(f"跳过 {name}: 已有真值")
            continue
        img = scan.load_and_resize(RAW_DIR/name)
        pts = scan._pick_corners(img)
        if len(pts) != 4:
            print(f"跳过 {name}: 只点了 {len(pts)} 个点，没写回")
            continue
        h,w = img.shape[:2]
        quad = scan._order_corners(np.asarray(pts, np.float32)) / np.array([w, h], np.float32)
        truth[name] = quad
        print(f"已标 {name}: {np.round(quad, 4).tolist()}")
        save_truth(truth, path)
    return truth


# 评价 标准答案与识别的结果的差距
def quad_metrics(det, truth, shape_wh):
    W,H = shape_wh
    scale = np.array([W,H], np.float32)
    d = scan._order_corners(np.asarray(det, np.float32).reshape(4, 2)) * scale
    t = scan._order_corners(np.asarray(truth, np.float32).reshape(4, 2)) * scale
    md = np.zeros((H,W),np.uint8)
    mt = np.zeros((H,W),np.uint8)
    cv2.fillPoly(md,[np.round(d).astype(np.int32)],1)
    cv2.fillPoly(mt,[np.round(t).astype(np.int32)],1)
    union = int(np.count_nonzero(md | mt))
    iou = int(np.count_nonzero(md & mt)) / union if union else 0.0

    ad = abs(cv2.contourArea(d.reshape(-1, 1, 2)))
    at = abs(cv2.contourArea(t.reshape(-1, 1, 2)))
    area_ratio = ad / at if at else 0.0

    err = np.linalg.norm(d - t, axis=1)
    err_max = float(err.max())
    return {
        "iou": float(iou),
        "area_ratio": float(area_ratio),
        "err_px_mean": float(err.mean()),
        "err_px_max": err_max,
        "err_pct_max": err_max / max(W, H) * 100.0,
    }

# 开启评测
def evaluate(detect, names=None, width=1440):
    truth = load_truth()
    if names is None:
        have = {p.name for p in RAW_DIR.glob("*") if p.suffix.lower() in {".jpg", ".png"}}
        for name in truth:
            if name not in have:
                print(f"警告: 真值里的 {name} 在 {RAW_DIR} 下不存在")
        missing = sorted(n for n in PAPER_IMAGES if (RAW_DIR / n).exists() and n not in truth)
        if missing:
            print(f"警告: {len(missing)} 张纸面图没有真值，本轮不评测: {', '.join(missing)}")
        names = sorted(n for n in truth if n in have)

    rows = []
    for name in names:
        if name not in truth:
            print(f"警告: {name} 没有真值，跳过")
            continue
        gray = scan.load_and_resize(RAW_DIR / name, width)
        H, W = gray.shape[:2]
        det = detect(gray)
        if det is None:
            rows.append({"name": name, "missed": True, "iou": None, "area_ratio": None,
                         "err_px_mean": None, "err_px_max": None, "err_pct_max": None})
        else:
            rows.append({"name": name, "missed": False,
                         **quad_metrics(det, truth[name], (W, H))})
    return rows


def self_check(names=None, width=1440):
    truth = load_truth()
    names = [n for n in (names or sorted(truth)) if n in truth]
    if not names:
        print("真值文件里还没有可用的图，先跑 --mark")
        return False
    bad = 0
    for name in names:
        H,W = scan.load_and_resize(RAW_DIR/name,width).shape[:2]
        m = quad_metrics(truth[name],truth[name],(W,H))
        ok = m["iou"] == 1.0 and m["area_ratio"] == 1.0 and m["err_px_max"] == 0.0
        print(f"{'OK  ' if ok else 'FAIL'} {name}  iou={m['iou']:.4f} "
              f"area={m['area_ratio']:.4f}  err_max={m['err_px_max']:.4f}px")
        bad += not ok

    print(f"self-check: {len(names) - bad}/{len(names)} 通过")
    return bad == 0


def main(argv=None):
    """命令行入口。

    py p3_quad.py --mark              逐张手点，补全 eval/truth_corners.json
    py p3_quad.py --mark --force      重标（覆盖已有）
    py p3_quad.py --self-check        尺子自校准
    py p3_quad.py                     用 §4 的 detect_quad 跑全量评测并打表
    py p3_quad.py --csv out.csv       同上，另存 CSV

    退出码：有 missed 或缺真值 → 1；全部命中 → 0。方便以后接 CI。
    """
    ap = argparse.ArgumentParser(description="P3 自动找边：真值标注与评测")
    ap.add_argument("--mark", action="store_true", help="逐张手点真值")
    ap.add_argument("--force", action="store_true", help="重标已有真值")
    ap.add_argument("--self-check", action="store_true", help="尺子自校准")
    ap.add_argument("--csv", type=Path, help="另存 CSV 到该路径")
    ap.add_argument("--width", type=int, default=1440, help="评测时缩到的长边")
    args = ap.parse_args(argv)

    if args.mark:
        names = [n for n in PAPER_IMAGES if (RAW_DIR / n).exists()]
        if not names:
            print(f"{RAW_DIR} 下没有纸面图")
            return 1
        mark_truth(names, force=args.force)
        return 0

    if args.self_check:
        return 0 if self_check() else 1

    rows = evaluate(detect_quad, width=args.width)
    if not rows:
        print("真值里没有任何可用图片，先跑 --mark")
        return 1

    print(f"{'name':<26}{'missed':>7}{'iou':>8}{'area':>8}"
          f"{'err_mean':>10}{'err_max':>9}{'err%max':>9}")
    for r in rows:
        if r["missed"]:
            print(f"{r['name']:<26}{'YES':>7}{'-':>8}{'-':>8}{'-':>10}{'-':>9}{'-':>9}")
        else:
            print(f"{r['name']:<26}{'':>7}{r['iou']:>8.4f}{r['area_ratio']:>8.4f}"
                  f"{r['err_px_mean']:>10.2f}{r['err_px_max']:>9.2f}"
                  f"{r['err_pct_max']:>9.3f}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"CSV 已写入 {args.csv}")

    missed = sum(1 for r in rows if r["missed"])
    print(f"共 {len(rows)} 张，漏检 {missed}")
    no_truth = [n for n in PAPER_IMAGES if (RAW_DIR / n).exists() and n not in load_truth()]
    if no_truth:
        # 缺真值 = 尺子没刻度，这时候退出码必须是 1，不许"看起来通过了"
        print(f"缺真值 {len(no_truth)} 张: {', '.join(no_truth)}")
        return 1
    return 1 if missed else 0

# 从灰度图算自动计算纸面四角，返回归一化 (4,2)；认不出返回 None
def detect_quad(gray):
    h, w = gray.shape[:2]
    if max(h, w) > 800:                      
        s = 800.0 / max(h, w)
        small = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = gray
    ih, iw = small.shape[:2]

    edges = cv2.Canny(cv2.GaussianBlur(small, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.02 * iw * ih:  # 太小 = 标签或噪点，宁可拒识
        return None

    approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
    if len(approx) != 4:
        return None
    pts = approx.reshape(4, 2)
    quad = scan._order_corners(np.asarray(pts, np.float32)) / np.array([iw, ih], np.float32)
    return np.clip(quad, 0.0, 1.0).astype(np.float32)


# 计算边缘强度图（梯度），值无上限
def _sobel_mag(ch):
    ch = cv2.GaussianBlur(ch.astype(np.float32),(EDGE_BLUR, EDGE_BLUR),0)
    return cv2.magnitude(cv2.Sobel(ch, cv2.CV_32F, 1, 0, 3),
                         cv2.Sobel(ch, cv2.CV_32F, 0, 1, 3))

def edge_maps(bgr):
    gray = _sobel_mag(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY))
    lab = cv2.cvtColor(bgr.astype(np.float32)/255.0,cv2.COLOR_BGR2LAB)
    a,b = lab[...,1],lab[...,2]
    m_chroma = np.maximum(_sobel_mag(b), _sobel_mag(cv2.magnitude(a, b)))
    g = gray / max(np.percentile(gray, EDGE_P99), 1e-6)
    c = m_chroma / max(np.percentile(m_chroma, EDGE_P99), 1e-6)
    return {"gray": g, "chroma": c, "comb": np.maximum(g, c)}

# 返回某一线段的方向角、位置、长度
def _segment_to_line(x1,y1,x2,y2):
    d = np.array([x2-x1,y2-y1],np.float64)
    length = float(np.linalg.norm(d))
    if length <= 1e-6:
        return None
    d /= length
    normal = np.array([-d[1],d[0]])
    theta = float(np.arctan2(normal[1],normal[0])) % np.pi

    # 折回后的法向才是 (cosθ,sinθ)；ρ 必须用它重算并允许为负。
    # 删掉翻转分支：(θ,ρ) 与 (θ,-ρ) 是两条不同的直线，翻号会把线镜像到原点另一侧。
    n2 = np.array([np.cos(theta),np.sin(theta)])
    rho = float(n2 @ np.array([x1,y1],np.float64))
    return theta,rho,length

def _diff_gap(a,b):
    diff = abs(a-b)%np.pi
    return min(diff,np.pi-diff)

def _strength(comb,ends,samples=64):
    x1,y1,x2,y2 = ends
    h,w = comb.shape[:2]
    t = np.linspace(0,1,samples)
    xs = np.clip(np.round(x1+(x2-x1)*t),0,w-1).astype(np.int32)
    ys = np.clip(np.round(y1+(y2-y1)*t),0,h-1).astype(np.int32)
    return float(comb[ys,xs].mean())

def line_segments(comb, bin_thr=EDGE_BIN, min_len_ratio=SEG_MIN_LEN,
                  max_gap_ratio=SEG_MAX_GAP, hough_thr=HOUGH_THR):
    """边图 → 原始线段清单（未聚簇）。短边定长度门限，别用长边。"""
    h, w = comb.shape[:2]
    short = min(h, w)
    binary = (comb > bin_thr).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(binary, 1, np.pi / 360, hough_thr,
                           minLineLength=int(short * min_len_ratio),
                           maxLineGap=int(short * max_gap_ratio))
    out = []
    if segs is None:
        return out
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float64):
        got = _segment_to_line(x1, y1, x2, y2)
        if got is None:
            continue
        theta, rho, length = got
        ends = (float(x1), float(y1), float(x2), float(y2))
        out.append({"theta": theta, "rho": rho, "len": length,
                    "strength": _strength(comb, ends), "ends": ends})
    return out


def stack_candidates(segs, d_theta=CLUSTER_D_THETA, d_rho=CLUSTER_D_RHO):
    """把同一条纸边被切碎的段并成一簇，按 len × strength 降序返回。"""
    tol_theta = np.radians(d_theta)
    ordered = sorted(segs, key=lambda s: -s["len"] * s["strength"])
    clusters = []
    for s in ordered:
        for c in clusters:
            if _diff_gap(s["theta"], c["theta"]) > tol_theta:
                continue
            if abs(s["rho"] - c["rho"]) > d_rho:
                continue
            w_new = s["len"] * s["strength"]
            w_old = c["weight"]
            theta = s["theta"]
            if abs(theta - c["theta"]) > np.pi / 2:      # 跨 0/π 边界，先搬同一侧再平均
                theta += -np.pi if theta > c["theta"] else np.pi
            c["theta"] = ((c["theta"] * w_old + theta * w_new) / (w_old + w_new)) % np.pi
            c["rho"] = (c["rho"] * w_old + s["rho"] * w_new) / (w_old + w_new)
            c["weight"] = w_old + w_new
            c["n"] += 1
            if s["len"] > c["len"]:
                c["len"] = s["len"]
                c["ends"] = s["ends"]
            break
        else:
            clusters.append({**s, "weight": s["len"] * s["strength"], "n": 1})
    for c in clusters:
        c.pop("weight", None)
    clusters.sort(key=lambda c: -c["len"] * c["strength"])
    return clusters


def line_candidates(bgr, **kw):
    """P3.1b 入口：彩色照片 → 直线候选清单。不挑边、不求交、不判纸在哪。"""
    return stack_candidates(line_segments(edge_maps(bgr)["comb"], **kw))


def _line_intersection(a, b, min_angle=MIN_CROSS_ANGLE):
    """两条法向式直线求交，近平行（夹角 < min_angle 度）返回 None。"""
    n1 = np.array([np.cos(a["theta"]), np.sin(a["theta"])])
    n2 = np.array([np.cos(b["theta"]), np.sin(b["theta"])])
    det = n1[0] * n2[1] - n1[1] * n2[0]
    if abs(det) < np.sin(np.radians(min_angle)):
        return None
    x = (a["rho"] * n2[1] - b["rho"] * n1[1]) / det
    y = (n1[0] * b["rho"] - n2[0] * a["rho"]) / det
    return float(x), float(y)


def corner_candidates(clusters, shape,
                      min_angle=MIN_CROSS_ANGLE, margin_ratio=CAND_MARGIN):
    """两两求交得到候选角点；允许落在画面外 margin_ratio × 长边 以内。"""
    h, w = shape[:2]
    m = margin_ratio * max(h, w)
    out = []
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            p = _line_intersection(clusters[i], clusters[j], min_angle)
            if p is None:
                continue
            x, y = p
            if not (-m <= x <= w - 1 + m and -m <= y <= h - 1 + m):
                continue
            out.append({"x": x, "y": y, "i": i, "j": j,
                        "angle": float(np.degrees(
                            _diff_gap(clusters[i]["theta"],
                                      clusters[j]["theta"])))})
    return out


def quad_candidates(bgr, min_angle=MIN_CROSS_ANGLE,
                    margin_ratio=CAND_MARGIN, **kw):
    """P3.2 入口：彩色照片 → 直线候选角点。不求四边形、不挑四条边。"""
    clusters = line_candidates(bgr, **kw)
    cands = corner_candidates(clusters, bgr.shape, min_angle, margin_ratio)
    return {"clusters": len(clusters),
            "candidates": cands,
            "status": "ok" if len(cands) >= 4 else "insufficient"}


def _side_coverage(quad_pts, segs, tol_deg=SIDE_TOL_DEG, tol_rho=SIDE_TOL_RHO):
    """四条边各自被共线线段覆盖的比例，返回 (cov_min, cov_avg)。

    坑：只把线段两个端点标 True 是错的，覆盖率永远是 ~0.01 这种假低值；
    必须把该线段在边方向上的投影区间 t1..t2 整段标 True。
    """
    per = []
    for k in range(4):
        a, b = quad_pts[k], quad_pts[(k + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            per.append(0.0)
            continue
        u = (b - a) / L
        th_t, rho_t, _ = _segment_to_line(*(a.tolist() + b.tolist()))
        cov = np.zeros(int(L) + 2, bool)
        for s in segs:
            if np.degrees(_diff_gap(s["theta"], th_t)) > tol_deg:
                continue
            if abs(abs(s["rho"]) - abs(rho_t)) > tol_rho:
                continue
            x1, y1, x2, y2 = s["ends"]
            t1 = float((np.array([x1, y1]) - a) @ u)
            t2 = float((np.array([x2, y2]) - a) @ u)
            lo, hi = max(min(t1, t2), 0.0), min(max(t1, t2), L)
            if hi > lo:
                cov[int(np.floor(lo)):int(np.ceil(hi)) + 1] = True
        per.append(float(cov.mean()))
    return min(per), sum(per) / 4


def _score_quad(quad_pts, segs, shape, reasons=None):
    """硬门筛选一个候选四边形：面积 / 凸性 / 内角 / 边覆盖。

    任一门不过返回 None；传 reasons 列表可收集可读原因（调试用）。
    """
    h, w = shape[:2]
    q = np.asarray(quad_pts, np.float32).reshape(4, 2)
    qi = q.astype(np.int32)

    area = abs(float(cv2.contourArea(qi))) / float(h * w)
    if not (PAGE_AREA_MIN <= area <= PAGE_AREA_MAX):
        if reasons is not None:
            reasons.append(f"area={area:.3f} not in [{PAGE_AREA_MIN}, {PAGE_AREA_MAX}]")
        return None

    if not cv2.isContourConvex(qi):
        if reasons is not None:
            reasons.append("not convex")
        return None

    angles = []
    for k in range(4):
        cur = q[k]
        va = q[(k - 1) % 4] - cur
        vb = q[(k + 1) % 4] - cur
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-6:
            if reasons is not None:
                reasons.append(f"degenerate vertex {k}")
            return None
        cosang = float(np.clip(float(va @ vb) / denom, -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosang))))
    angle_min, angle_max = min(angles), max(angles)
    if angle_min < PAGE_ANGLE_MIN or angle_max > PAGE_ANGLE_MAX:
        if reasons is not None:
            reasons.append(f"angle=[{angle_min:.1f}, {angle_max:.1f}] not in "
                           f"[{PAGE_ANGLE_MIN}, {PAGE_ANGLE_MAX}]")
        return None

    cov_min, cov_avg = _side_coverage(q, segs)
    if cov_min < SIDE_COV_MIN:
        if reasons is not None:
            reasons.append(f"cov_min={cov_min:.3f} < {SIDE_COV_MIN}")
        return None

    return {"area": area, "angle_min": angle_min, "angle_max": angle_max,
            "cov_min": cov_min, "cov_avg": cov_avg, "score": cov_avg}


def detect_page(bgr, scale=P3_SCALE):
    """任意尺寸 BGR 照片 → 归一化四角 + 诊断。找不到可信四边形返回 insufficient。"""
    h, w = bgr.shape[:2]
    s = scale / float(max(h, w))
    small = cv2.resize(bgr, (int(round(w * s)), int(round(h * s))),
                       interpolation=cv2.INTER_AREA) if s < 1.0 else bgr
    sh, sw = small.shape[:2]
    segs = line_segments(edge_maps(small)["comb"])
    clusters = stack_candidates(segs)
    cands = corner_candidates(clusters, small.shape)      # 允许落在画面外 2%
    best = None
    for idx in itertools.combinations(range(len(cands)), 4):
        pts = np.array([(cands[i]["x"], cands[i]["y"]) for i in idx], np.float32)
        q = scan._order_corners(pts)
        sc = _score_quad(q, segs, small.shape)
        if sc is None:
            continue
        if best is None or sc["score"] > best[0]["score"]:
            best = (sc, q)
    if best is None:
        return {"status": "insufficient", "corners": None,
                "clusters": len(clusters), "candidates": len(cands)}
    sc, q = best
    norm = np.clip(q / np.float32([sw, sh]), 0.0, 1.0)     # ← 必须 clip
    return {"status": "ok",
            "corners": norm,
            "clusters": len(clusters), "candidates": len(cands),
            **{k: sc[k] for k in ("area", "angle_min", "angle_max",
                                  "cov_min", "cov_avg", "score")}}

if __name__ == "__main__":
    sys.exit(main())
