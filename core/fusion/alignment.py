"""Conservative input-to-reference homographies. All distances in canvas pixels."""

from time import perf_counter

import cv2 as cv
import numpy as np

LIMITS = {
    "ratio": 0.76,
    "ransac": 3.0,
    "min_inliers": 12,
    "min_ratio": 0.32,
    "min_hull": 0.055,
    "min_overlap": 0.5,
}


def features(a, m):
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    return cv.SIFT_create(3500).detectAndCompute(g, m.astype(np.uint8) * 255)


def pairs(d, e):
    if d is None or e is None or min(len(d), len(e)) < 2:
        return []
    return [
        a
        for a, b in cv.BFMatcher().knnMatch(d, e, k=2)
        if a.distance < LIMITS["ratio"] * b.distance
    ]


def project(points, H):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H)[:, 0]


def geometry(H, w, h):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    depths = corners @ H[2, :2] + H[2, 2]
    if depths.min() <= 0 or depths.max() > 2 * depths.min():
        return False
    q = project(corners, H)
    if not cv.isContourConvex(q) or cv.contourArea(q, oriented=True) <= 0:
        return False
    if np.any(np.abs(q / [w, h] - 0.5) > 1.35):
        return False
    for x, y in corners:
        J = H[:2, :2] - np.outer(project([[x, y]], H)[0], H[2, :2])
        s = np.linalg.svd(J / (H[2] @ [x, y, 1]), compute_uv=False)
        if s[1] < 0.42 or s[0] > 2.4 or s[0] > 2 * s[1]:
            return False
    return True


def register(a, m, ref, rm, rf, trace=None):
    start = perf_counter()
    h, w = m.shape
    k, d = features(a, m)
    l, e = rf
    back = {(p.trainIdx, p.queryIdx) for p in pairs(e, d)}
    good = [p for p in pairs(d, e) if (p.queryIdx, p.trainIdx) in back]
    info = {
        "features": len(k),
        "reference_features": len(l),
        "initial": len(k) if e is not None else 0,
        "matches": len(good),
        "inliers": 0,
        "ratio": 0.0,
        "hull": 0.0,
        "coverage": None,
        "error": None,
        "H": None,
        "fixed": False,
    }

    def finish(reason, img=None, mask=None):
        info.update(
            reason=reason, accepted=img is not None, ms=(perf_counter() - start) * 1000
        )
        return img, mask, info

    if trace is not None:
        trace.update(k=k, l=l, good=good, inliers=[])
    if np.array_equal(a, ref) and np.array_equal(m, rm) and m.any():
        info.update(H=np.eye(3).tolist(), coverage=1.0, fixed=True, error=0.0)
        img = a.copy()
        img[~m] = 0
        return finish("identical", img, m.copy())
    if len(good) < 4:
        return finish("few_matches")
    u = np.float32([k[p.queryIdx].pt for p in good])
    v = np.float32([l[p.trainIdx].pt for p in good])
    H, flag = cv.findHomography(u, v, cv.RANSAC, LIMITS["ransac"])
    if H is None:
        return finish("degenerate")
    ok = flag.ravel().astype(bool)
    if trace is not None:
        trace["inliers"] = [p for p, b in zip(good, ok) if b]
    if not ok.any():
        return finish("no_consensus")
    u, v = u[ok], v[ok]
    hull = min(cv.contourArea(cv.convexHull(z)) for z in (u, v)) / (h * w)
    dist = np.linalg.norm(u - v, axis=1)
    error = np.linalg.norm(project(u, H) - v, axis=1)
    info.update(
        inliers=len(u),
        ratio=float(ok.mean()),
        hull=hull,
        candidate=H.tolist(),
        error=float(error.mean()),
        shift=float(np.median(dist)),
    )
    if len(u) < LIMITS["min_inliers"] or ok.mean() < LIMITS["min_ratio"]:
        return finish("weak_consensus")
    if hull < LIMITS["min_hull"]:
        return finish("clustered")
    if error.mean() > 1.8 or not geometry(H, w, h):
        return finish("unsafe_projection")
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if (
        np.percentile(dist, 90) < 0.8
        and np.linalg.norm(project(corners, H) - corners, axis=1).max() < 1.5
    ):
        H = np.eye(3)
        info["fixed"] = True
    # Exclude bilinear samples touching padding or a mask hole.
    valid = cv.warpPerspective(m.astype(np.float32), H, (w, h)) >= 1.0
    coverage = (valid & rm).sum() / max(1, int(rm.sum()))
    info.update(coverage=float(coverage), H=H.tolist())
    if coverage < LIMITS["min_overlap"]:
        return finish("low_overlap")
    img = cv.warpPerspective(a, H, (w, h))
    img[~valid] = 0
    return finish("identity" if info["fixed"] else "homography", img, valid)
